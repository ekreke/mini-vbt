package health

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// DefaultGoogleAuthURL is Google's OAuth 2.0 authorization endpoint.
	DefaultGoogleAuthURL = "https://accounts.google.com/o/oauth2/v2/auth"
	// DefaultGoogleTokenURL is Google's OAuth 2.0 token exchange and refresh endpoint.
	DefaultGoogleTokenURL = "https://oauth2.googleapis.com/token"
	// GoogleHealthProxyEnv is the dedicated proxy environment variable for Google Health traffic only.
	GoogleHealthProxyEnv = "GOOGLE_HEALTH_PROXY"

	defaultDialTimeoutMS = 2500
	defaultTimeoutSec    = 5
	maxQueryWindowDays   = 14
	defaultQueryDays     = 7
	maxPageSize          = 25
	maxAPIResponseBytes  = 1 * 1024 * 1024
)

// GoogleClientConfig configures the isolated Google Health REST API v4 and OAuth 2.0 HTTP client.
type GoogleClientConfig struct {
	BaseURL       string
	AuthURL       string
	TokenURL      string
	ClientID      string
	ClientSecret  string
	RedirectURL   string
	ProxyURL      string
	Scopes        []string
	DialTimeoutMS int
	TimeoutSec    int
	Now           func() time.Time
}

// APIError represents an HTTP-level error returned by Google OAuth or Google Health REST APIs.
// It never contains client secrets, access tokens, or refresh tokens.
type APIError struct {
	StatusCode int
	Code       string
	Message    string
	DataType   string
}

func (e *APIError) Error() string {
	var b strings.Builder
	fmt.Fprintf(&b, "google health api error (http %d", e.StatusCode)
	if e.DataType != "" {
		fmt.Fprintf(&b, ", data_type=%s", e.DataType)
	}
	if e.Code != "" {
		fmt.Fprintf(&b, ", code=%s", e.Code)
	}
	b.WriteString(")")
	if e.Message != "" {
		fmt.Fprintf(&b, ": %s", e.Message)
	}
	return b.String()
}

// IsUnauthorized reports whether err is an HTTP 401 APIError.
func IsUnauthorized(err error) bool {
	var apiErr *APIError
	return errors.As(err, &apiErr) && apiErr.StatusCode == http.StatusUnauthorized
}

// IsForbidden reports whether err is an HTTP 403 APIError.
func IsForbidden(err error) bool {
	var apiErr *APIError
	return errors.As(err, &apiErr) && apiErr.StatusCode == http.StatusForbidden
}

// IsPermanentClientError reports whether err is a non-retryable 4xx APIError (excluding 401, 403, 429).
func IsPermanentClientError(err error) bool {
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		return false
	}
	if apiErr.StatusCode < 400 || apiErr.StatusCode >= 500 {
		return false
	}
	switch apiErr.StatusCode {
	case http.StatusUnauthorized, http.StatusForbidden, http.StatusRequestTimeout, http.StatusTooManyRequests:
		return false
	default:
		return true
	}
}

// IsNetworkOrTransientError reports whether err represents unreachable network, timeout, or transient server error.
func IsNetworkOrTransientError(err error) bool {
	if err == nil {
		return false
	}
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		return apiErr.StatusCode >= 500 || apiErr.StatusCode == http.StatusTooManyRequests || apiErr.StatusCode == http.StatusRequestTimeout
	}
	return true
}

// ReadinessFetchResult carries metrics parsed across Google Health v4 data types plus any Partial Consent warnings.
type ReadinessFetchResult struct {
	LatestHRBPM         int
	LatestHRTimeUnixSec int64
	RestingHRBPM        int
	HRVRMSSDMS          float64
	SleepDurationMin    int
	Warnings            []string
}

// GoogleClient implements pure-stdlib OAuth 2.0 and Google Health REST API v4 calls over an isolated transport.
type GoogleClient struct {
	baseURL         string
	authURL         string
	tokenURL        string
	clientID        string
	clientSecret    string
	redirectURL     string
	scopes          []string
	proxyConfigured bool
	httpClient      *http.Client
	now             func() time.Time
}

// NewGoogleClient constructs a GoogleClient with a dedicated *http.Transport (never touching http.DefaultTransport).
func NewGoogleClient(cfg GoogleClientConfig) (*GoogleClient, error) {
	baseURL := strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	if baseURL == "" {
		baseURL = model.DefaultGoogleHealthBaseURL
	}
	authURL := strings.TrimSpace(cfg.AuthURL)
	if authURL == "" {
		authURL = DefaultGoogleAuthURL
	}
	tokenURL := strings.TrimSpace(cfg.TokenURL)
	if tokenURL == "" {
		tokenURL = DefaultGoogleTokenURL
	}

	dialMS := cfg.DialTimeoutMS
	if dialMS <= 0 {
		dialMS = defaultDialTimeoutMS
	}
	timeoutSec := cfg.TimeoutSec
	if timeoutSec <= 0 {
		timeoutSec = defaultTimeoutSec
	}
	dialTimeout := time.Duration(dialMS) * time.Millisecond
	reqTimeout := time.Duration(timeoutSec) * time.Second

	proxyRaw := strings.TrimSpace(cfg.ProxyURL)
	if proxyRaw == "" {
		proxyRaw = strings.TrimSpace(os.Getenv(GoogleHealthProxyEnv))
	}

	var proxyFn func(*http.Request) (*url.URL, error)
	proxyConfigured := false
	if proxyRaw != "" {
		parsedProxy, err := url.Parse(proxyRaw)
		if err != nil || parsedProxy.Scheme == "" || parsedProxy.Host == "" {
			return nil, fmt.Errorf("google health: invalid proxy_url %q", proxyRaw)
		}
		proxyFn = http.ProxyURL(parsedProxy)
		proxyConfigured = true
	}

	transport := &http.Transport{
		Proxy: proxyFn,
		DialContext: (&net.Dialer{
			Timeout:   dialTimeout,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		TLSHandshakeTimeout:   dialTimeout,
		ResponseHeaderTimeout: reqTimeout,
		ExpectContinueTimeout: 1 * time.Second,
		MaxIdleConns:          8,
		MaxIdleConnsPerHost:   4,
		IdleConnTimeout:       30 * time.Second,
	}

	scopes := cfg.Scopes
	if len(scopes) == 0 {
		scopes = DefaultGoogleHealthScopes()
	} else {
		scopes = append([]string(nil), scopes...)
	}

	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = func() time.Time { return time.Now().UTC() }
	}

	return &GoogleClient{
		baseURL:         baseURL,
		authURL:         authURL,
		tokenURL:        tokenURL,
		clientID:        strings.TrimSpace(cfg.ClientID),
		clientSecret:    strings.TrimSpace(cfg.ClientSecret),
		redirectURL:     strings.TrimSpace(cfg.RedirectURL),
		scopes:          scopes,
		proxyConfigured: proxyConfigured,
		httpClient: &http.Client{
			Transport: transport,
			Timeout:   reqTimeout,
		},
		now: nowFn,
	}, nil
}

// ProxyConfigured reports whether an isolated proxy is configured on this client's transport.
func (c *GoogleClient) ProxyConfigured() bool {
	return c != nil && c.proxyConfigured
}

// Configured reports whether OAuth client credentials and redirect URL are present.
func (c *GoogleClient) Configured() bool {
	return c != nil && c.clientID != "" && c.clientSecret != "" && c.redirectURL != ""
}

// BuildAuthURL generates the Google OAuth 2.0 consent URL with offline access and incremental scope support.
func (c *GoogleClient) BuildAuthURL(state string) (string, error) {
	if c.clientID == "" || c.redirectURL == "" {
		return "", errors.New("google health oauth client_id and redirect_url are required")
	}
	if strings.TrimSpace(state) == "" {
		return "", errors.New("oauth state must not be empty")
	}
	parsed, err := url.Parse(c.authURL)
	if err != nil {
		return "", fmt.Errorf("invalid oauth auth_url: %w", err)
	}
	q := parsed.Query()
	q.Set("client_id", c.clientID)
	q.Set("redirect_uri", c.redirectURL)
	q.Set("response_type", "code")
	q.Set("scope", strings.Join(c.scopes, " "))
	q.Set("access_type", "offline")
	q.Set("prompt", "consent")
	q.Set("include_granted_scopes", "true")
	q.Set("state", state)
	parsed.RawQuery = q.Encode()
	return parsed.String(), nil
}

type oauthTokenResponse struct {
	AccessToken  string `json:"access_token"`
	RefreshToken string `json:"refresh_token"`
	TokenType    string `json:"token_type"`
	ExpiresIn    int64  `json:"expires_in"`
	Scope        string `json:"scope"`
	Error        string `json:"error"`
	ErrorDesc    string `json:"error_description"`
}

// ExchangeCode exchanges an OAuth 2.0 authorization code for access and refresh tokens.
func (c *GoogleClient) ExchangeCode(ctx context.Context, code string) (OAuthToken, error) {
	if !c.Configured() {
		return OAuthToken{}, errors.New("google health oauth credentials are not configured")
	}
	code = strings.TrimSpace(code)
	if code == "" {
		return OAuthToken{}, errors.New("authorization code must not be empty")
	}
	form := url.Values{
		"grant_type":    {"authorization_code"},
		"code":          {code},
		"client_id":     {c.clientID},
		"client_secret": {c.clientSecret},
		"redirect_uri":  {c.redirectURL},
	}
	return c.postTokenForm(ctx, form, "")
}

// RefreshToken exchanges a persisted refresh token for a fresh access token.
func (c *GoogleClient) RefreshToken(ctx context.Context, refreshToken string) (OAuthToken, error) {
	if c.clientID == "" || c.clientSecret == "" {
		return OAuthToken{}, errors.New("google health oauth credentials are not configured")
	}
	refreshToken = strings.TrimSpace(refreshToken)
	if refreshToken == "" {
		return OAuthToken{}, errors.New("refresh token must not be empty")
	}
	form := url.Values{
		"grant_type":    {"refresh_token"},
		"refresh_token": {refreshToken},
		"client_id":     {c.clientID},
		"client_secret": {c.clientSecret},
	}
	return c.postTokenForm(ctx, form, refreshToken)
}

func (c *GoogleClient) postTokenForm(ctx context.Context, form url.Values, fallbackRefresh string) (OAuthToken, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.tokenURL, strings.NewReader(form.Encode()))
	if err != nil {
		return OAuthToken{}, fmt.Errorf("google oauth request build failed: %w", err)
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return OAuthToken{}, sanitizeTransportError(err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxAPIResponseBytes))
	if err != nil {
		return OAuthToken{}, fmt.Errorf("google oauth response read failed: %w", err)
	}

	var parsed oauthTokenResponse
	_ = json.Unmarshal(body, &parsed)

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		code := strings.TrimSpace(parsed.Error)
		msg := strings.TrimSpace(parsed.ErrorDesc)
		if msg == "" {
			msg = http.StatusText(resp.StatusCode)
		}
		return OAuthToken{}, &APIError{
			StatusCode: resp.StatusCode,
			Code:       code,
			Message:    msg,
		}
	}

	if strings.TrimSpace(parsed.AccessToken) == "" {
		return OAuthToken{}, errors.New("google oauth token response missing access_token")
	}

	tok := OAuthToken{
		AccessToken:  parsed.AccessToken,
		RefreshToken: parsed.RefreshToken,
		TokenType:    parsed.TokenType,
		Scope:        parsed.Scope,
	}
	if tok.RefreshToken == "" {
		tok.RefreshToken = fallbackRefresh
	}
	if tok.TokenType == "" {
		tok.TokenType = "Bearer"
	}
	if parsed.ExpiresIn > 0 {
		tok.ExpiryUnixSec = c.now().UTC().Add(time.Duration(parsed.ExpiresIn) * time.Second).Unix()
	}
	return tok, nil
}

// Probe performs a fast HEAD connectivity check against baseURL using the fast dial timeout.
// Any HTTP response (including 401/403/404) proves network reachability.
func (c *GoogleClient) Probe(ctx context.Context) ProbeResult {
	start := time.Now()
	checkedAt := c.now().UTC().Unix()
	res := ProbeResult{
		ProxyConfigured:  c.proxyConfigured,
		CheckedAtUnixSec: checkedAt,
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodHead, c.baseURL, nil)
	if err != nil {
		res.Reachable = false
		res.NetworkState = NetworkStateDegradedUnreachable
		res.LatencyMS = time.Since(start).Milliseconds()
		res.Error = err.Error()
		res.Message = "Google Health 探测地址无效。"
		return res
	}

	resp, err := c.httpClient.Do(req)
	res.LatencyMS = time.Since(start).Milliseconds()
	if err != nil {
		res.Reachable = false
		res.NetworkState = NetworkStateDegradedUnreachable
		res.Error = sanitizeTransportError(err).Error()
		res.Message = "无法连接到 Google Health 接口（网络不可达或连接超时），已切换为本地离线模式。"
		return res
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))

	res.Reachable = true
	res.HTTPStatus = resp.StatusCode
	res.NetworkState = NetworkStateOnline
	res.Message = fmt.Sprintf("Google Health 网络连通正常（HTTP %d，延迟 %dms）。", resp.StatusCode, res.LatencyMS)
	return res
}

// FetchReadiness queries heart-rate, daily-resting-heart-rate, daily-heart-rate-variability, and sleep
// from Google Health REST API v4 using a query window <= 14 days and pageSize <= 25.
// HTTP 403 on individual data types degrades gracefully as Partial Consent warnings.
func (c *GoogleClient) FetchReadiness(ctx context.Context, accessToken string) (ReadinessFetchResult, error) {
	if strings.TrimSpace(accessToken) == "" {
		return ReadinessFetchResult{}, &APIError{
			StatusCode: http.StatusUnauthorized,
			Code:       "missing_token",
			Message:    "access token is empty",
		}
	}

	endTime := c.now().UTC()
	window := defaultQueryDays * 24 * time.Hour
	if maxWin := maxQueryWindowDays * 24 * time.Hour; window > maxWin {
		window = maxWin
	}
	startTime := endTime.Add(-window)

	var out ReadinessFetchResult

	// 1. Heart rate (latest reading).
	hrPoints, err := c.fetchDataPoints(ctx, accessToken, "heart-rate", startTime, endTime, maxPageSize)
	if err != nil {
		if IsForbidden(err) {
			out.Warnings = append(out.Warnings, "Google Health 未授予心率（heart-rate）读取权限（HTTP 403），已跳过该项。")
		} else {
			return out, err
		}
	} else {
		bpm, ts := parseLatestHeartRate(hrPoints)
		if bpm > 0 {
			out.LatestHRBPM = bpm
			out.LatestHRTimeUnixSec = ts
		}
	}

	// 2. Daily resting heart rate.
	rhrPoints, err := c.fetchDataPoints(ctx, accessToken, "daily-resting-heart-rate", startTime, endTime, maxPageSize)
	if err != nil {
		if IsForbidden(err) {
			out.Warnings = append(out.Warnings, "Google Health 未授予静息心率（daily-resting-heart-rate）读取权限（HTTP 403），已跳过该项。")
		} else {
			return out, err
		}
	} else {
		if rhr := parseLatestRestingHR(rhrPoints); rhr > 0 {
			out.RestingHRBPM = rhr
		}
	}

	// 3. Daily heart rate variability (RMSSD).
	hrvPoints, err := c.fetchDataPoints(ctx, accessToken, "daily-heart-rate-variability", startTime, endTime, maxPageSize)
	if err != nil {
		if IsForbidden(err) {
			out.Warnings = append(out.Warnings, "Google Health 未授予心率变异性（daily-heart-rate-variability）读取权限（HTTP 403），已跳过该项。")
		} else {
			return out, err
		}
	} else {
		if hrv := parseLatestHRV(hrvPoints); hrv > 0 {
			out.HRVRMSSDMS = hrv
		}
	}

	// 4. Sleep duration (strictly pageSize <= 25).
	sleepPoints, err := c.fetchDataPoints(ctx, accessToken, "sleep", startTime, endTime, maxPageSize)
	if err != nil {
		if IsForbidden(err) {
			out.Warnings = append(out.Warnings, "Google Health 未授予睡眠（sleep）读取权限（HTTP 403），已跳过该项。")
		} else {
			return out, err
		}
	} else {
		if mins := parseLatestSleepMinutes(sleepPoints); mins > 0 {
			out.SleepDurationMin = mins
		}
	}

	return out, nil
}

func (c *GoogleClient) fetchDataPoints(
	ctx context.Context,
	accessToken string,
	dataType string,
	startTime, endTime time.Time,
	pageSize int,
) ([]map[string]any, error) {
	if pageSize <= 0 || pageSize > maxPageSize {
		pageSize = maxPageSize
	}
	if endTime.Sub(startTime) > maxQueryWindowDays*24*time.Hour {
		startTime = endTime.Add(-maxQueryWindowDays * 24 * time.Hour)
	}

	endpoint := fmt.Sprintf("%s/users/me/dataTypes/%s/dataPoints", c.baseURL, url.PathEscape(dataType))
	u, err := url.Parse(endpoint)
	if err != nil {
		return nil, fmt.Errorf("invalid dataPoints url: %w", err)
	}
	q := u.Query()
	q.Set("startTime", startTime.UTC().Format(time.RFC3339))
	q.Set("endTime", endTime.UTC().Format(time.RFC3339))
	q.Set("pageSize", strconv.Itoa(pageSize))
	u.RawQuery = q.Encode()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, fmt.Errorf("build dataPoints request for %s: %w", dataType, err)
	}
	req.Header.Set("Authorization", "Bearer "+accessToken)
	req.Header.Set("Accept", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, sanitizeTransportError(err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxAPIResponseBytes))
	if err != nil {
		return nil, fmt.Errorf("read %s response: %w", dataType, err)
	}

	if resp.StatusCode == http.StatusNotFound {
		return nil, nil
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, parseGoogleAPIError(resp.StatusCode, dataType, body)
	}
	if len(bytes.TrimSpace(body)) == 0 {
		return nil, nil
	}

	var envelope struct {
		DataPoints      []map[string]any `json:"dataPoints"`
		SnakeDataPoints []map[string]any `json:"data_points"`
	}
	if err := json.Unmarshal(body, &envelope); err != nil {
		return nil, fmt.Errorf("parse %s dataPoints json: %w", dataType, err)
	}
	if len(envelope.DataPoints) > 0 {
		return envelope.DataPoints, nil
	}
	return envelope.SnakeDataPoints, nil
}

// CreateExercise writes a completed VBT strength workout to Google Health REST API v4.
func (c *GoogleClient) CreateExercise(ctx context.Context, accessToken string, item OutboxItem) (string, error) {
	if strings.TrimSpace(accessToken) == "" {
		return "", &APIError{
			StatusCode: http.StatusUnauthorized,
			Code:       "missing_token",
			Message:    "access token is empty",
			DataType:   "exercise",
		}
	}

	payload := map[string]any{
		"clientDataId": item.SessionID,
		"exercise": map[string]any{
			"exerciseType": "STRENGTH_TRAINING",
			"displayName":  exerciseDisplayName(item.ExerciseType),
			"notes":        item.Notes,
			"interval": map[string]any{
				"startTime": item.StartTimeRFC3339,
				"endTime":   item.EndTimeRFC3339,
			},
			"metrics": map[string]any{
				"totalSets":     item.TotalSets,
				"totalReps":     item.TotalReps,
				"totalVolumeKg": item.TotalVolumeKg,
			},
		},
	}

	rawBody, err := json.Marshal(payload)
	if err != nil {
		return "", fmt.Errorf("marshal exercise payload: %w", err)
	}

	endpoint := fmt.Sprintf("%s/users/me/dataTypes/exercise/dataPoints", c.baseURL)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(rawBody))
	if err != nil {
		return "", fmt.Errorf("build exercise request: %w", err)
	}
	req.Header.Set("Authorization", "Bearer "+accessToken)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return "", sanitizeTransportError(err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxAPIResponseBytes))
	if err != nil {
		return "", fmt.Errorf("read exercise response: %w", err)
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", parseGoogleAPIError(resp.StatusCode, "exercise", body)
	}

	var parsed struct {
		Name        string `json:"name"`
		ID          string `json:"id"`
		DataPointID string `json:"dataPointId"`
	}
	_ = json.Unmarshal(body, &parsed)
	switch {
	case strings.TrimSpace(parsed.Name) != "":
		return strings.TrimSpace(parsed.Name), nil
	case strings.TrimSpace(parsed.DataPointID) != "":
		return strings.TrimSpace(parsed.DataPointID), nil
	case strings.TrimSpace(parsed.ID) != "":
		return strings.TrimSpace(parsed.ID), nil
	default:
		return "google_v4:exercise:" + item.SessionID, nil
	}
}

func exerciseDisplayName(ex model.ExerciseType) string {
	switch ex {
	case model.ExerciseSquat:
		return "Mini-VBT Barbell Squat"
	case model.ExerciseBenchPress:
		return "Mini-VBT Bench Press"
	case model.ExerciseDeadlift:
		return "Mini-VBT Deadlift"
	case model.ExerciseOverheadPress:
		return "Mini-VBT Overhead Press"
	default:
		return "Mini-VBT Strength Training"
	}
}

func parseGoogleAPIError(statusCode int, dataType string, body []byte) *APIError {
	var envelope struct {
		Error struct {
			Code    any    `json:"code"`
			Status  string `json:"status"`
			Message string `json:"message"`
		} `json:"error"`
		Message string `json:"message"`
	}
	_ = json.Unmarshal(body, &envelope)

	code := strings.TrimSpace(envelope.Error.Status)
	if code == "" && envelope.Error.Code != nil {
		code = fmt.Sprint(envelope.Error.Code)
	}
	msg := strings.TrimSpace(envelope.Error.Message)
	if msg == "" {
		msg = strings.TrimSpace(envelope.Message)
	}
	if msg == "" {
		msg = http.StatusText(statusCode)
	}
	// Truncate unexpected verbose error strings to avoid leaking payloads.
	if len(msg) > 200 {
		msg = msg[:200]
	}
	return &APIError{
		StatusCode: statusCode,
		Code:       code,
		Message:    msg,
		DataType:   dataType,
	}
}

func sanitizeTransportError(err error) error {
	if err == nil {
		return nil
	}
	// Strip query strings from *url.Error so tokens or auth codes never appear in logs.
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		safeURL := urlErr.URL
		if parsed, parseErr := url.Parse(safeURL); parseErr == nil {
			parsed.RawQuery = ""
			parsed.User = nil
			safeURL = parsed.String()
		}
		return fmt.Errorf("%s %s: %w", urlErr.Op, safeURL, urlErr.Err)
	}
	return err
}

func parseLatestHeartRate(points []map[string]any) (int, int64) {
	var bestBPM int
	var bestTS int64
	for _, dp := range points {
		bpm := extractFloat(dp,
			[]string{"heartRate", "beatsPerMinute"},
			[]string{"heart_rate", "beats_per_minute"},
			[]string{"heartRate", "bpm"},
			[]string{"beatsPerMinute"},
			[]string{"bpm"},
			[]string{"value"},
		)
		if bpm <= 0 {
			continue
		}
		ts := extractTimestampUnix(dp,
			[]string{"heartRate", "sampleTime"},
			[]string{"heart_rate", "sample_time"},
			[]string{"sampleTime"},
			[]string{"interval", "endTime"},
			[]string{"interval", "startTime"},
			[]string{"endTime"},
			[]string{"startTime"},
		)
		if bestBPM == 0 || ts >= bestTS {
			bestBPM = int(math.Round(bpm))
			bestTS = ts
		}
	}
	return bestBPM, bestTS
}

func parseLatestRestingHR(points []map[string]any) int {
	var bestVal int
	var bestTS int64
	for _, dp := range points {
		val := extractFloat(dp,
			[]string{"dailyRestingHeartRate", "beatsPerMinute"},
			[]string{"daily_resting_heart_rate", "beats_per_minute"},
			[]string{"restingHeartRate", "beatsPerMinute"},
			[]string{"beatsPerMinute"},
			[]string{"bpm"},
			[]string{"value"},
		)
		if val <= 0 {
			continue
		}
		ts := extractTimestampUnix(dp,
			[]string{"interval", "endTime"},
			[]string{"interval", "startTime"},
			[]string{"date"},
			[]string{"endTime"},
			[]string{"startTime"},
		)
		if bestVal == 0 || ts >= bestTS {
			bestVal = int(math.Round(val))
			bestTS = ts
		}
	}
	return bestVal
}

func parseLatestHRV(points []map[string]any) float64 {
	var bestVal float64
	var bestTS int64
	for _, dp := range points {
		val := extractFloat(dp,
			[]string{"dailyHeartRateVariability", "rmssdMilliseconds"},
			[]string{"daily_heart_rate_variability", "rmssd_milliseconds"},
			[]string{"dailyHeartRateVariability", "rmssdMs"},
			[]string{"heartRateVariability", "rmssdMilliseconds"},
			[]string{"rmssdMilliseconds"},
			[]string{"rmssdMs"},
			[]string{"rmssd"},
			[]string{"value"},
		)
		if val <= 0 {
			continue
		}
		ts := extractTimestampUnix(dp,
			[]string{"interval", "endTime"},
			[]string{"interval", "startTime"},
			[]string{"date"},
			[]string{"endTime"},
			[]string{"startTime"},
		)
		if bestVal == 0 || ts >= bestTS {
			bestVal = math.Round(val*10) / 10
			bestTS = ts
		}
	}
	return bestVal
}

func parseLatestSleepMinutes(points []map[string]any) int {
	var bestMin int
	var bestTS int64
	for _, dp := range points {
		mins := extractFloat(dp,
			[]string{"sleep", "durationMinutes"},
			[]string{"sleep", "minutesAsleep"},
			[]string{"sleep", "summary", "minutesAsleep"},
			[]string{"sleep", "summary", "totalMinutesAsleep"},
			[]string{"durationMinutes"},
			[]string{"minutesAsleep"},
		)
		if mins <= 0 {
			if durStr := extractString(dp, []string{"sleep", "duration"}, []string{"duration"}); durStr != "" {
				if d, err := time.ParseDuration(durStr); err == nil && d > 0 {
					mins = d.Minutes()
				}
			}
		}
		if mins <= 0 {
			startTS := extractTimestampUnix(dp,
				[]string{"sleep", "interval", "startTime"},
				[]string{"interval", "startTime"},
				[]string{"startTime"},
			)
			endTS := extractTimestampUnix(dp,
				[]string{"sleep", "interval", "endTime"},
				[]string{"interval", "endTime"},
				[]string{"endTime"},
			)
			if startTS > 0 && endTS > startTS {
				mins = float64(endTS-startTS) / 60.0
			}
		}
		if mins <= 0 {
			continue
		}
		ts := extractTimestampUnix(dp,
			[]string{"sleep", "interval", "endTime"},
			[]string{"interval", "endTime"},
			[]string{"endTime"},
			[]string{"startTime"},
		)
		if bestMin == 0 || ts >= bestTS {
			bestMin = int(math.Round(mins))
			bestTS = ts
		}
	}
	return bestMin
}

func lookupNested(root map[string]any, path []string) (any, bool) {
	var cur any = root
	for _, key := range path {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil, false
		}
		next, exists := m[key]
		if !exists {
			return nil, false
		}
		cur = next
	}
	return cur, true
}

func extractFloat(root map[string]any, paths ...[]string) float64 {
	for _, p := range paths {
		v, ok := lookupNested(root, p)
		if !ok || v == nil {
			continue
		}
		switch n := v.(type) {
		case float64:
			if !math.IsNaN(n) && !math.IsInf(n, 0) {
				return n
			}
		case int:
			return float64(n)
		case int64:
			return float64(n)
		case string:
			if f, err := strconv.ParseFloat(strings.TrimSpace(n), 64); err == nil && !math.IsNaN(f) && !math.IsInf(f, 0) {
				return f
			}
		}
	}
	return 0
}

func extractString(root map[string]any, paths ...[]string) string {
	for _, p := range paths {
		v, ok := lookupNested(root, p)
		if !ok || v == nil {
			continue
		}
		if s, ok := v.(string); ok && strings.TrimSpace(s) != "" {
			return strings.TrimSpace(s)
		}
	}
	return ""
}

func extractTimestampUnix(root map[string]any, paths ...[]string) int64 {
	for _, p := range paths {
		v, ok := lookupNested(root, p)
		if !ok || v == nil {
			continue
		}
		switch t := v.(type) {
		case string:
			s := strings.TrimSpace(t)
			if s == "" {
				continue
			}
			for _, layout := range []string{time.RFC3339Nano, time.RFC3339, "2006-01-02"} {
				if parsed, err := time.Parse(layout, s); err == nil {
					return parsed.UTC().Unix()
				}
			}
		case float64:
			if t > 0 {
				return int64(t)
			}
		}
	}
	return 0
}
