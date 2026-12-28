package hal

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"log"
	"math"
	"os"
	"sync"
	"syscall"

	"github.com/ekreke/mini-vbt/internal/clock"
	"github.com/ekreke/mini-vbt/internal/model"
)

const (
	// Linux I2C ioctl request code to select a 7-bit slave address.
	i2cSlaveIoctl = 0x0703

	// QMI8658 6-axis IMU constants (primary Songguo / MaixCAM2 onboard IMU).
	qmi8658AddrPrimary   = 0x6b
	qmi8658AddrSecondary = 0x6a
	qmi8658RegWhoAmI     = 0x00
	qmi8658WhoAmIValue   = 0x05
	qmi8658RegCtrl1      = 0x02
	qmi8658RegCtrl2      = 0x03
	qmi8658RegCtrl3      = 0x04
	qmi8658RegCtrl7      = 0x08
	qmi8658RegAxL        = 0x35

	// QMI8658 full-scale sensitivity for CTRL2=0x15 (+/-4g, 235Hz) and CTRL3=0x55 (+/-512dps, 235Hz).
	qmi8658AccelFullScaleG = 4.0
	qmi8658GyroFullScaleDS = 512.0

	// BMI270 fallback constants.
	bmi270RegChipID = 0x00
	bmi270ChipIDVal = 0x24
	bmi270RegData   = 0x0c

	// MPU6050 fallback constants.
	mpu6050RegPwrMgmt1 = 0x6b
	mpu6050RegWhoAmI   = 0x75
	mpu6050RegAccelOut = 0x3b
)

// ErrIMUUnavailable indicates no supported I2C IMU chip was detected on the host/board.
var ErrIMUUnavailable = errors.New("hal: imu sensor unavailable")

type imuChipKind int

const (
	imuChipNone imuChipKind = iota
	imuChipQMI8658
	imuChipBMI270
	imuChipMPU6050
)

// AX620EIMU implements IMU over Linux /dev/i2c-<bus> for QMI8658 (and BMI270/MPU6050 fallbacks).
// When the I2C device or chip is absent, Open logs gracefully and marks the sensor unavailable
// so ReadSample returns ErrIMUUnavailable without blocking camera or NPU startup.
type AX620EIMU struct {
	mu            sync.Mutex
	bus           int
	addr          uint8
	devPath       string
	customDevPath bool
	clk           clock.Clock
	file          *os.File
	chip          imuChipKind
	opened        bool
	available     bool
}

// AX620EIMUOption configures an AX620EIMU instance.
type AX620EIMUOption func(*AX620EIMU)

// WithIMUDevicePath overrides the default /dev/i2c-<bus> path (primarily for testing).
func WithIMUDevicePath(path string) AX620EIMUOption {
	return func(m *AX620EIMU) {
		m.devPath = path
		m.customDevPath = true
	}
}

// NewAX620EIMU constructs an I2C-backed AX620E IMU sensor handle.
func NewAX620EIMU(bus int, addr uint8, clk clock.Clock, opts ...AX620EIMUOption) *AX620EIMU {
	if bus < 0 {
		bus = 0
	}
	if clk == nil {
		clk = clock.NewMonotonicClock()
	}
	m := &AX620EIMU{
		bus:  bus,
		addr: addr,
		clk:  clk,
	}
	for _, opt := range opts {
		opt(m)
	}
	if m.devPath == "" {
		m.devPath = fmt.Sprintf("/dev/i2c-%d", m.bus)
	}
	return m
}

// Open probes /dev/i2c-<bus> for QMI8658, BMI270, or MPU6050.
// If the bus or chip is missing, Open logs the reason, marks the sensor unavailable, and returns nil.
func (m *AX620EIMU) Open(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if m.opened {
		return nil
	}
	m.opened = true
	m.available = false
	m.chip = imuChipNone

	paths := []string{m.devPath}
	if !m.customDevPath && m.bus == 0 {
		// On MaixCAM2 / Songguo, onboard I2C peripherals sit on /dev/i2c-1; fall back to /dev/i2c-0.
		paths = []string{"/dev/i2c-1", "/dev/i2c-0"}
	}

	var lastErr error
	for _, devPath := range paths {
		f, err := os.OpenFile(devPath, os.O_RDWR, 0)
		if err != nil {
			lastErr = err
			continue
		}
		chip, activeAddr, probeErr := m.probeAndInitLocked(f)
		if probeErr != nil {
			_ = f.Close()
			lastErr = probeErr
			continue
		}
		m.devPath = devPath
		m.file = f
		m.chip = chip
		m.addr = activeAddr
		m.available = true
		return nil
	}

	log.Printf("hal: ax620e imu unavailable (probed %v): %v", paths, lastErr)
	return nil
}

// Available reports whether a supported IMU sensor was successfully detected and initialized.
func (m *AX620EIMU) Available() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.available
}

// ReadSample reads one timestamped 6-axis sample from the active I2C IMU sensor.
func (m *AX620EIMU) ReadSample(ctx context.Context) (model.IMUSample, error) {
	if err := ctx.Err(); err != nil {
		return model.IMUSample{}, err
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if !m.opened {
		return model.IMUSample{}, ErrIMUNotOpen
	}
	if !m.available || m.file == nil {
		return model.IMUSample{}, ErrIMUUnavailable
	}

	tsNS := m.clk.NowNS()
	switch m.chip {
	case imuChipQMI8658:
		var raw [12]byte
		if err := i2cReadRegs(m.file, qmi8658RegAxL, raw[:]); err != nil {
			return model.IMUSample{}, fmt.Errorf("hal: read qmi8658 sample: %w", err)
		}
		ax := int16(binary.LittleEndian.Uint16(raw[0:2]))
		ay := int16(binary.LittleEndian.Uint16(raw[2:4]))
		az := int16(binary.LittleEndian.Uint16(raw[4:6]))
		gx := int16(binary.LittleEndian.Uint16(raw[6:8]))
		gy := int16(binary.LittleEndian.Uint16(raw[8:10]))
		gz := int16(binary.LittleEndian.Uint16(raw[10:12]))
		return MapQMI8658RawToIMUSample(ax, ay, az, gx, gy, gz, tsNS), nil

	case imuChipBMI270:
		var raw [12]byte
		if err := i2cReadRegs(m.file, bmi270RegData, raw[:]); err != nil {
			return model.IMUSample{}, fmt.Errorf("hal: read bmi270 sample: %w", err)
		}
		ax := int16(binary.LittleEndian.Uint16(raw[0:2]))
		ay := int16(binary.LittleEndian.Uint16(raw[2:4]))
		az := int16(binary.LittleEndian.Uint16(raw[4:6]))
		gx := int16(binary.LittleEndian.Uint16(raw[6:8]))
		gy := int16(binary.LittleEndian.Uint16(raw[8:10]))
		gz := int16(binary.LittleEndian.Uint16(raw[10:12]))
		return mapSignedRawToIMUSample(ax, ay, az, gx, gy, gz, 2.0, 2000.0, tsNS), nil

	case imuChipMPU6050:
		var raw [14]byte
		if err := i2cReadRegs(m.file, mpu6050RegAccelOut, raw[:]); err != nil {
			return model.IMUSample{}, fmt.Errorf("hal: read mpu6050 sample: %w", err)
		}
		ax := int16(binary.BigEndian.Uint16(raw[0:2]))
		ay := int16(binary.BigEndian.Uint16(raw[2:4]))
		az := int16(binary.BigEndian.Uint16(raw[4:6]))
		gx := int16(binary.BigEndian.Uint16(raw[8:10]))
		gy := int16(binary.BigEndian.Uint16(raw[10:12]))
		gz := int16(binary.BigEndian.Uint16(raw[12:14]))
		return mapSignedRawToIMUSample(ax, ay, az, gx, gy, gz, 2.0, 250.0, tsNS), nil

	default:
		return model.IMUSample{}, ErrIMUUnavailable
	}
}

// Close releases the underlying I2C file descriptor.
func (m *AX620EIMU) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.opened = false
	m.available = false
	m.chip = imuChipNone
	if m.file != nil {
		err := m.file.Close()
		m.file = nil
		return err
	}
	return nil
}

// MapQMI8658RawToIMUSample converts signed 16-bit QMI8658 registers (+/-4g accel, +/-512dps gyro)
// into a timestamped model.IMUSample in SI units (m/s^2 and rad/s).
func MapQMI8658RawToIMUSample(ax, ay, az, gx, gy, gz int16, tsNS int64) model.IMUSample {
	return mapSignedRawToIMUSample(
		ax, ay, az, gx, gy, gz,
		qmi8658AccelFullScaleG,
		qmi8658GyroFullScaleDS,
		tsNS,
	)
}

func mapSignedRawToIMUSample(ax, ay, az, gx, gy, gz int16, accelFSG, gyroFSDS float64, tsNS int64) model.IMUSample {
	const fullScaleLSB = 32768.0
	accelScale := (accelFSG * model.GravityMPS2) / fullScaleLSB
	gyroScale := (gyroFSDS * (math.Pi / 180.0)) / fullScaleLSB
	return model.IMUSample{
		TimestampNS: tsNS,
		AccelMPS2: model.Vec3{
			X: float64(ax) * accelScale,
			Y: float64(ay) * accelScale,
			Z: float64(az) * accelScale,
		},
		GyroRadPS: model.Vec3{
			X: float64(gx) * gyroScale,
			Y: float64(gy) * gyroScale,
			Z: float64(gz) * gyroScale,
		},
	}
}

func (m *AX620EIMU) probeAndInitLocked(f *os.File) (imuChipKind, uint8, error) {
	candidates := []uint8{qmi8658AddrPrimary, qmi8658AddrSecondary, 0x68, 0x69}
	if m.addr != 0 {
		candidates = []uint8{m.addr}
	}

	// Probe QMI8658 first (WHO_AM_I register 0x00 == 0x05).
	for _, addr := range candidates {
		if err := i2cSetSlave(f, addr); err != nil {
			continue
		}
		var id [1]byte
		if err := i2cReadRegs(f, qmi8658RegWhoAmI, id[:]); err == nil && id[0] == qmi8658WhoAmIValue {
			if err := initQMI8658(f); err != nil {
				return imuChipNone, 0, err
			}
			return imuChipQMI8658, addr, nil
		}
	}

	// Probe BMI270 (CHIP_ID register 0x00 == 0x24).
	for _, addr := range candidates {
		if err := i2cSetSlave(f, addr); err != nil {
			continue
		}
		var id [1]byte
		if err := i2cReadRegs(f, bmi270RegChipID, id[:]); err == nil && id[0] == bmi270ChipIDVal {
			return imuChipBMI270, addr, nil
		}
	}

	// Probe MPU6050 (WHO_AM_I register 0x75 == 0x68 or 0x70).
	for _, addr := range candidates {
		if err := i2cSetSlave(f, addr); err != nil {
			continue
		}
		var id [1]byte
		if err := i2cReadRegs(f, mpu6050RegWhoAmI, id[:]); err == nil && (id[0] == 0x68 || id[0] == 0x70) {
			_ = i2cWriteReg(f, mpu6050RegPwrMgmt1, 0x00)
			return imuChipMPU6050, addr, nil
		}
	}

	return imuChipNone, 0, errors.New("no supported IMU (QMI8658/BMI270/MPU6050) detected")
}

func initQMI8658(f *os.File) error {
	// CTRL1: enable address auto-increment + little-endian mode.
	if err := i2cWriteReg(f, qmi8658RegCtrl1, 0x60); err != nil {
		return fmt.Errorf("write qmi8658 CTRL1: %w", err)
	}
	// CTRL2: +/-4g full-scale, ~235Hz ODR.
	if err := i2cWriteReg(f, qmi8658RegCtrl2, 0x15); err != nil {
		return fmt.Errorf("write qmi8658 CTRL2: %w", err)
	}
	// CTRL3: +/-512dps full-scale, ~235Hz ODR.
	if err := i2cWriteReg(f, qmi8658RegCtrl3, 0x55); err != nil {
		return fmt.Errorf("write qmi8658 CTRL3: %w", err)
	}
	// CTRL7: enable accelerometer and gyroscope.
	if err := i2cWriteReg(f, qmi8658RegCtrl7, 0x03); err != nil {
		return fmt.Errorf("write qmi8658 CTRL7: %w", err)
	}
	return nil
}

func i2cSetSlave(f *os.File, addr uint8) error {
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), uintptr(i2cSlaveIoctl), uintptr(addr))
	if errno != 0 {
		return errno
	}
	return nil
}

func i2cWriteReg(f *os.File, reg, val byte) error {
	buf := [2]byte{reg, val}
	n, err := f.Write(buf[:])
	if err != nil {
		return err
	}
	if n != len(buf) {
		return fmt.Errorf("short i2c write: %d/%d", n, len(buf))
	}
	return nil
}

func i2cReadRegs(f *os.File, reg byte, dst []byte) error {
	if _, err := f.Write([]byte{reg}); err != nil {
		return err
	}
	n, err := f.Read(dst)
	if err != nil {
		return err
	}
	if n != len(dst) {
		return fmt.Errorf("short i2c read: %d/%d", n, len(dst))
	}
	return nil
}
