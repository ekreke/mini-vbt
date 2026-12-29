package ui

import (
	"errors"
	"fmt"
)

// qrVersionSpec holds ISO/IEC 18004 parameters for Byte mode with Error Correction Level M.
type qrVersionSpec struct {
	version       int
	size          int
	totalDataCW   int
	numBlocks     int
	dataPerBlock  int
	ecPerBlock    int
	alignCenter   int // 0 for version 1 (no alignment pattern)
	maxByteLength int
}

// qrSpecsM defines ISO/IEC 18004 EC Level M specifications for Versions 1 through 6.
// All six versions use uniform-size Reed-Solomon blocks and 8-bit byte count indicators.
var qrSpecsM = []qrVersionSpec{
	{version: 1, size: 21, totalDataCW: 16, numBlocks: 1, dataPerBlock: 16, ecPerBlock: 10, alignCenter: 0, maxByteLength: 14},
	{version: 2, size: 25, totalDataCW: 28, numBlocks: 1, dataPerBlock: 28, ecPerBlock: 16, alignCenter: 18, maxByteLength: 26},
	{version: 3, size: 29, totalDataCW: 44, numBlocks: 1, dataPerBlock: 44, ecPerBlock: 26, alignCenter: 22, maxByteLength: 42},
	{version: 4, size: 33, totalDataCW: 64, numBlocks: 2, dataPerBlock: 32, ecPerBlock: 18, alignCenter: 26, maxByteLength: 62},
	{version: 5, size: 37, totalDataCW: 86, numBlocks: 2, dataPerBlock: 43, ecPerBlock: 24, alignCenter: 30, maxByteLength: 84},
	{version: 6, size: 41, totalDataCW: 108, numBlocks: 4, dataPerBlock: 27, ecPerBlock: 16, alignCenter: 34, maxByteLength: 106},
}

// gfExp and gfLog hold precomputed GF(256) exponent and logarithm tables
// for the QR primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D).
var (
	gfExp [512]byte
	gfLog [256]byte
)

func init() {
	x := 1
	for i := 0; i < 255; i++ {
		gfExp[i] = byte(x)
		gfLog[x] = byte(i)
		x <<= 1
		if x >= 256 {
			x ^= 0x11D
		}
	}
	for i := 255; i < 512; i++ {
		gfExp[i] = gfExp[i-255]
	}
}

func gfMul(a, b byte) byte {
	if a == 0 || b == 0 {
		return 0
	}
	return gfExp[int(gfLog[a])+int(gfLog[b])]
}

// rsGeneratorPoly returns the degree-ecLen Reed-Solomon generator polynomial
// prod_{i=0}^{ecLen-1} (x + alpha^i) in descending power order.
func rsGeneratorPoly(ecLen int) []byte {
	gen := make([]byte, 1, ecLen+1)
	gen[0] = 1
	for i := 0; i < ecLen; i++ {
		root := gfExp[i]
		next := make([]byte, len(gen)+1)
		for j := 0; j < len(gen); j++ {
			next[j] ^= gen[j]
			next[j+1] ^= gfMul(gen[j], root)
		}
		gen = next
	}
	return gen
}

// rsComputeEC computes ecLen Reed-Solomon error-correction codewords for data.
func rsComputeEC(data []byte, ecLen int) []byte {
	gen := rsGeneratorPoly(ecLen)
	rem := make([]byte, ecLen)
	for _, b := range data {
		factor := b ^ rem[0]
		copy(rem, rem[1:])
		rem[ecLen-1] = 0
		if factor == 0 {
			continue
		}
		for j := 0; j < ecLen; j++ {
			rem[j] ^= gfMul(gen[j+1], factor)
		}
	}
	return rem
}

// EncodeQR encodes data in Byte mode with Error Correction Level M (Versions 1-6)
// and returns an NxN boolean matrix where true represents a dark module.
func EncodeQR(data string) ([][]bool, error) {
	raw := []byte(data)
	if len(raw) == 0 {
		return nil, errors.New("qr payload must not be empty")
	}

	var spec qrVersionSpec
	found := false
	for _, s := range qrSpecsM {
		if len(raw) <= s.maxByteLength {
			spec = s
			found = true
			break
		}
	}
	if !found {
		return nil, fmt.Errorf("qr payload length %d exceeds max supported %d bytes", len(raw), qrSpecsM[len(qrSpecsM)-1].maxByteLength)
	}

	dataCW := encodeByteModeCodewords(raw, spec.totalDataCW)
	stream := interleaveBlocks(dataCW, spec)

	base := makeMatrix(spec.size)
	isFunc := makeMatrix(spec.size)
	placeFunctionPatterns(base, isFunc, spec)
	placeDataBits(base, isFunc, stream)

	bestMask := 0
	bestPenalty := int(^uint(0) >> 1)
	var bestMatrix [][]bool

	for mask := 0; mask < 8; mask++ {
		cand := cloneMatrix(base)
		applyMask(cand, isFunc, mask)
		placeFormatBits(cand, 0, mask) // EC Level M indicator is 0b00
		penalty := scorePenalty(cand)
		if penalty < bestPenalty {
			bestPenalty = penalty
			bestMask = mask
			bestMatrix = cand
		}
	}
	_ = bestMask
	return bestMatrix, nil
}

// encodeByteModeCodewords builds the padded Byte-mode data codeword sequence.
func encodeByteModeCodewords(raw []byte, totalDataCW int) []byte {
	totalBits := totalDataCW * 8
	bits := make([]byte, 0, totalBits)

	appendBits := func(val, count int) {
		for i := count - 1; i >= 0; i-- {
			if (val & (1 << i)) != 0 {
				bits = append(bits, 1)
			} else {
				bits = append(bits, 0)
			}
		}
	}

	// Byte mode indicator (0100) + 8-bit character count + payload bytes.
	appendBits(0x4, 4)
	appendBits(len(raw), 8)
	for _, b := range raw {
		appendBits(int(b), 8)
	}

	// Terminator: up to 4 zero bits.
	term := totalBits - len(bits)
	if term > 4 {
		term = 4
	}
	appendBits(0, term)

	// Pad to next 8-bit byte boundary.
	if rem := len(bits) % 8; rem != 0 {
		appendBits(0, 8-rem)
	}

	cw := make([]byte, len(bits)/8, totalDataCW)
	for i := 0; i < len(cw); i++ {
		var v byte
		for b := 0; b < 8; b++ {
			v = (v << 1) | bits[i*8+b]
		}
		cw[i] = v
	}

	// Alternate standard pad codewords 0xEC and 0x11.
	padBytes := [2]byte{0xEC, 0x11}
	for idx := 0; len(cw) < totalDataCW; idx++ {
		cw = append(cw, padBytes[idx&1])
	}
	return cw
}

// interleaveBlocks splits data codewords into Reed-Solomon blocks and interleaves data then EC bytes.
func interleaveBlocks(dataCW []byte, spec qrVersionSpec) []byte {
	dataBlocks := make([][]byte, spec.numBlocks)
	ecBlocks := make([][]byte, spec.numBlocks)

	for b := 0; b < spec.numBlocks; b++ {
		start := b * spec.dataPerBlock
		end := start + spec.dataPerBlock
		block := dataCW[start:end]
		dataBlocks[b] = block
		ecBlocks[b] = rsComputeEC(block, spec.ecPerBlock)
	}

	totalLen := spec.numBlocks * (spec.dataPerBlock + spec.ecPerBlock)
	out := make([]byte, 0, totalLen)
	for i := 0; i < spec.dataPerBlock; i++ {
		for b := 0; b < spec.numBlocks; b++ {
			out = append(out, dataBlocks[b][i])
		}
	}
	for i := 0; i < spec.ecPerBlock; i++ {
		for b := 0; b < spec.numBlocks; b++ {
			out = append(out, ecBlocks[b][i])
		}
	}
	return out
}

func makeMatrix(n int) [][]bool {
	m := make([][]bool, n)
	for i := range m {
		m[i] = make([]bool, n)
	}
	return m
}

func cloneMatrix(src [][]bool) [][]bool {
	n := len(src)
	dst := make([][]bool, n)
	for i := range src {
		dst[i] = make([]bool, n)
		copy(dst[i], src[i])
	}
	return dst
}

func placeFunctionPatterns(m, isFunc [][]bool, spec qrVersionSpec) {
	n := spec.size

	// Place the three 7x7 finder patterns with 1-module light separators.
	placeFinder(m, isFunc, 0, 0)
	placeFinder(m, isFunc, 0, n-7)
	placeFinder(m, isFunc, n-7, 0)

	// Place single alignment pattern for versions 2..6.
	if spec.alignCenter > 0 {
		placeAlignment(m, isFunc, spec.alignCenter, spec.alignCenter)
	}

	// Place horizontal and vertical timing patterns on row 6 and col 6.
	for i := 8; i < n-8; i++ {
		dark := (i % 2) == 0
		m[6][i] = dark
		isFunc[6][i] = true
		m[i][6] = dark
		isFunc[i][6] = true
	}

	// Place fixed dark module at (4*version + 9, 8).
	m[4*spec.version+9][8] = true
	isFunc[4*spec.version+9][8] = true

	// Reserve all format information modules so data placement skips them.
	for i := 0; i <= 8; i++ {
		if i != 6 {
			isFunc[8][i] = true
			isFunc[i][8] = true
		}
	}
	for i := 0; i < 8; i++ {
		isFunc[8][n-1-i] = true
	}
	for i := 0; i < 7; i++ {
		isFunc[n-1-i][8] = true
	}
}

func placeFinder(m, isFunc [][]bool, top, left int) {
	n := len(m)
	for dr := -1; dr <= 7; dr++ {
		r := top + dr
		if r < 0 || r >= n {
			continue
		}
		for dc := -1; dc <= 7; dc++ {
			c := left + dc
			if c < 0 || c >= n {
				continue
			}
			isFunc[r][c] = true
			if dr == -1 || dr == 7 || dc == -1 || dc == 7 {
				m[r][c] = false
				continue
			}
			if dr == 0 || dr == 6 || dc == 0 || dc == 6 || (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4) {
				m[r][c] = true
			} else {
				m[r][c] = false
			}
		}
	}
}

func placeAlignment(m, isFunc [][]bool, cr, cc int) {
	for dr := -2; dr <= 2; dr++ {
		for dc := -2; dc <= 2; dc++ {
			r := cr + dr
			c := cc + dc
			isFunc[r][c] = true
			dist := absInt(dr)
			if d := absInt(dc); d > dist {
				dist = d
			}
			m[r][c] = dist == 0 || dist == 2
		}
	}
}

// placeDataBits fills non-function modules in standard two-column upward/downward zig-zag order.
func placeDataBits(m, isFunc [][]bool, stream []byte) {
	n := len(m)
	totalBits := len(stream) * 8
	bitIdx := 0

	upward := true
	for col := n - 1; col > 0; col -= 2 {
		// Skip vertical timing pattern column.
		if col == 6 {
			col--
		}
		for step := 0; step < n; step++ {
			row := step
			if upward {
				row = n - 1 - step
			}
			for dx := 0; dx < 2; dx++ {
				c := col - dx
				if isFunc[row][c] {
					continue
				}
				var bit bool
				if bitIdx < totalBits {
					b := stream[bitIdx>>3]
					bit = (b & (1 << (7 - (bitIdx & 7)))) != 0
					bitIdx++
				}
				m[row][c] = bit
			}
		}
		upward = !upward
	}
}

func applyMask(m, isFunc [][]bool, mask int) {
	n := len(m)
	for r := 0; r < n; r++ {
		for c := 0; c < n; c++ {
			if isFunc[r][c] {
				continue
			}
			var invert bool
			switch mask {
			case 0:
				invert = (r+c)%2 == 0
			case 1:
				invert = r%2 == 0
			case 2:
				invert = c%3 == 0
			case 3:
				invert = (r+c)%3 == 0
			case 4:
				invert = (r/2+c/3)%2 == 0
			case 5:
				invert = (r*c)%2+(r*c)%3 == 0
			case 6:
				invert = ((r*c)%2+(r*c)%3)%2 == 0
			case 7:
				invert = ((r+c)%2+(r*c)%3)%2 == 0
			}
			if invert {
				m[r][c] = !m[r][c]
			}
		}
	}
}

// formatBitsBCH computes the 15-bit masked BCH format string per ISO/IEC 18004 Annex C.
func formatBitsBCH(ecIndicator, mask int) int {
	data := ((ecIndicator & 0x3) << 3) | (mask & 0x7)
	rem := data << 10
	for i := 4; i >= 0; i-- {
		if (rem & (1 << (i + 10))) != 0 {
			rem ^= 0x537 << i
		}
	}
	return ((data << 10) | rem) ^ 0x5412
}

// placeFormatBits writes both redundant copies of the 15-bit format string into the matrix.
func placeFormatBits(m [][]bool, ecIndicator, mask int) {
	n := len(m)
	bits := formatBitsBCH(ecIndicator, mask)

	bitAt := func(pos int) bool {
		return (bits & (1 << pos)) != 0
	}

	// Copy 1 around top-left finder (MSB bit 14 at (8,0) down to LSB bit 0 at (0,8)).
	tlCoords := [15][2]int{
		{0, 8}, {1, 8}, {2, 8}, {3, 8}, {4, 8}, {5, 8}, {7, 8}, {8, 8},
		{8, 7}, {8, 5}, {8, 4}, {8, 3}, {8, 2}, {8, 1}, {8, 0},
	}
	for pos := 0; pos < 15; pos++ {
		r, c := tlCoords[pos][0], tlCoords[pos][1]
		m[r][c] = bitAt(pos)
	}

	// Copy 2 split across bottom-left (bits 14..8) and top-right (bits 7..0).
	for i := 0; i < 7; i++ {
		m[n-1-i][8] = bitAt(14 - i)
	}
	for i := 0; i < 8; i++ {
		m[8][n-8+i] = bitAt(7 - i)
	}
}

// scorePenalty evaluates the standard four ISO/IEC 18004 mask penalty rules.
func scorePenalty(m [][]bool) int {
	n := len(m)
	penalty := 0

	// Rule 1: runs of 5+ same-colored modules in rows and columns.
	for r := 0; r < n; r++ {
		runLen := 1
		for c := 1; c < n; c++ {
			if m[r][c] == m[r][c-1] {
				runLen++
			} else {
				if runLen >= 5 {
					penalty += 3 + (runLen - 5)
				}
				runLen = 1
			}
		}
		if runLen >= 5 {
			penalty += 3 + (runLen - 5)
		}
	}
	for c := 0; c < n; c++ {
		runLen := 1
		for r := 1; r < n; r++ {
			if m[r][c] == m[r-1][c] {
				runLen++
			} else {
				if runLen >= 5 {
					penalty += 3 + (runLen - 5)
				}
				runLen = 1
			}
		}
		if runLen >= 5 {
			penalty += 3 + (runLen - 5)
		}
	}

	// Rule 2: 2x2 solid blocks of same color.
	for r := 0; r < n-1; r++ {
		for c := 0; c < n-1; c++ {
			v := m[r][c]
			if m[r][c+1] == v && m[r+1][c] == v && m[r+1][c+1] == v {
				penalty += 3
			}
		}
	}

	// Rule 3: finder-like 1:1:3:1:1 patterns preceded or followed by 4 light modules.
	for r := 0; r < n; r++ {
		for c := 0; c <= n-11; c++ {
			if isFinderLikeRow(m, r, c) {
				penalty += 40
			}
		}
	}
	for c := 0; c < n; c++ {
		for r := 0; r <= n-11; r++ {
			if isFinderLikeCol(m, r, c) {
				penalty += 40
			}
		}
	}

	// Rule 4: deviation of dark module ratio from 50%.
	dark := 0
	for r := 0; r < n; r++ {
		for c := 0; c < n; c++ {
			if m[r][c] {
				dark++
			}
		}
	}
	total := n * n
	k := absInt(dark*20-total*10) / total
	penalty += k * 10
	return penalty
}

func isFinderLikeRow(m [][]bool, r, c int) bool {
	// Pattern A: 1 0 1 1 1 0 1 0 0 0 0
	if m[r][c] && !m[r][c+1] && m[r][c+2] && m[r][c+3] && m[r][c+4] && !m[r][c+5] && m[r][c+6] &&
		!m[r][c+7] && !m[r][c+8] && !m[r][c+9] && !m[r][c+10] {
		return true
	}
	// Pattern B: 0 0 0 0 1 0 1 1 1 0 1
	if !m[r][c] && !m[r][c+1] && !m[r][c+2] && !m[r][c+3] && m[r][c+4] && !m[r][c+5] &&
		m[r][c+6] && m[r][c+7] && m[r][c+8] && !m[r][c+9] && m[r][c+10] {
		return true
	}
	return false
}

func isFinderLikeCol(m [][]bool, r, c int) bool {
	if m[r][c] && !m[r+1][c] && m[r+2][c] && m[r+3][c] && m[r+4][c] && !m[r+5][c] && m[r+6][c] &&
		!m[r+7][c] && !m[r+8][c] && !m[r+9][c] && !m[r+10][c] {
		return true
	}
	if !m[r][c] && !m[r+1][c] && !m[r+2][c] && !m[r+3][c] && m[r+4][c] && !m[r+5][c] &&
		m[r+6][c] && m[r+7][c] && m[r+8][c] && !m[r+9][c] && m[r+10][c] {
		return true
	}
	return false
}

// DrawQR renders a QR module matrix with a crisp white quiet zone and pure black modules
// into an RGB24 buffer at top-left pixel coordinate (x, y).
func DrawQR(buf []byte, w, h, x, y, modulePx, quietModules int, matrix [][]bool) {
	n := len(matrix)
	if n == 0 || modulePx <= 0 || w <= 0 || h <= 0 || len(buf) < w*h*3 {
		return
	}
	if quietModules < 0 {
		quietModules = 0
	}

	totalPx := (n + 2*quietModules) * modulePx
	fillRect(buf, w, h, x, y, totalPx, totalPx, 255, 255, 255)

	ox := x + quietModules*modulePx
	oy := y + quietModules*modulePx
	for r := 0; r < n; r++ {
		row := matrix[r]
		py := oy + r*modulePx
		for c := 0; c < len(row); c++ {
			if !row[c] {
				continue
			}
			fillRect(buf, w, h, ox+c*modulePx, py, modulePx, modulePx, 0, 0, 0)
		}
	}
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}
