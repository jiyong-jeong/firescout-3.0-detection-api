"""
Metrics Manager for Multi-Worker Processing Statistics
Uses multiprocessing.shared_memory for cross-worker shared state

Structure:
- previous_period: Completed period metrics (shown in API)
- current_period: Currently collecting metrics
"""
import os
import struct
import time
import fcntl
from datetime import datetime, timezone, timedelta
from multiprocessing import shared_memory
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

# Lock file path for cross-process synchronization
LOCK_FILE_PATH = "/tmp/firescout_metrics.lock"

# Korea Standard Time (UTC+9)
KST = timezone(timedelta(hours=9))

# Test mode: reset at every 0, 5, 10, ... minutes
# Production mode: reset at 00:00 KST daily
TEST_MODE = False  # Set to False for production (daily reset at 00:00 KST)

# Shared memory configuration
SHARED_MEMORY_NAME = "firescout_metrics_v2"
MAX_WORKERS = 32  # Maximum number of workers supported

# Each worker slot: 7 doubles (pid, fire_time, fire_count, plate_time, plate_count, human_time, human_count)
SLOT_FORMAT = "d" * 7  # 7 doubles per worker
SLOT_SIZE = struct.calcsize(SLOT_FORMAT)  # 56 bytes

# Header: previous_period_start, previous_period_end, current_period_start
HEADER_FORMAT = "d" * 3
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 24 bytes

# Layout:
# [HEADER: 24 bytes] [PREVIOUS_SLOTS: 32*56=1792 bytes] [CURRENT_SLOTS: 32*56=1792 bytes]
PREVIOUS_OFFSET = HEADER_SIZE
CURRENT_OFFSET = HEADER_SIZE + (MAX_WORKERS * SLOT_SIZE)
TOTAL_SIZE = HEADER_SIZE + (MAX_WORKERS * SLOT_SIZE * 2)  # 24 + 1792 + 1792 = 3608 bytes


def get_current_period_start_kst() -> datetime:
    """
    Get the start time of the current metrics period in KST.

    Test mode: Returns the most recent 5-minute mark (e.g., 14:00, 14:05, 14:10)
    Production mode: Returns today's 00:00 KST
    """
    now = datetime.now(KST)

    if TEST_MODE:
        # Round down to nearest 5-minute mark
        minutes_rounded = (now.minute // 5) * 5
        return now.replace(minute=minutes_rounded, second=0, microsecond=0)
    else:
        # Daily reset at 00:00 KST
        return now.replace(hour=0, minute=0, second=0, microsecond=0)


def get_previous_period_kst() -> tuple[datetime, datetime]:
    """
    Get the start and end time of the previous period in KST.

    Test mode: Previous 5-minute window
    Production mode: Yesterday 00:00 to today 00:00
    """
    now = datetime.now(KST)

    if TEST_MODE:
        # Current period start
        minutes_rounded = (now.minute // 5) * 5
        current_start = now.replace(minute=minutes_rounded, second=0, microsecond=0)
        # Previous period is 5 minutes before
        previous_end = current_start
        previous_start = previous_end - timedelta(minutes=5)
        return previous_start, previous_end
    else:
        # Yesterday
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        yesterday_start = today_start - timedelta(days=1)
        return yesterday_start, today_start


def get_next_reset_time_kst() -> datetime:
    """
    Get the next reset time in KST.

    Test mode: Next 5-minute mark
    Production mode: Tomorrow 00:00 KST
    """
    now = datetime.now(KST)

    if TEST_MODE:
        # Next 5-minute mark
        minutes_rounded = ((now.minute // 5) + 1) * 5
        if minutes_rounded >= 60:
            next_reset = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        else:
            next_reset = now.replace(minute=minutes_rounded, second=0, microsecond=0)
        return next_reset
    else:
        # Tomorrow 00:00 KST
        tomorrow = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        return tomorrow


class MetricsManager:
    """
    Manages processing metrics across multiple uvicorn workers.
    Uses shared_memory for cross-process communication.
    Each worker writes to its own slot to avoid write conflicts.

    Two sets of metrics are maintained:
    - previous_period: Completed period (shown in API)
    - current_period: Currently collecting
    """

    _instance: Optional['MetricsManager'] = None
    _shm: Optional[shared_memory.SharedMemory] = None
    _is_creator: bool = False
    _lock_file: Optional[int] = None  # File descriptor for lock

    def __init__(self):
        """Initialize the metrics manager with shared memory."""
        self._worker_id = f"worker-{os.getpid()}"
        self._pid = os.getpid()
        self._init_lock_file()
        self._slot_index = self._find_or_allocate_slot()

    def _init_lock_file(self):
        """Initialize lock file for cross-process synchronization."""
        try:
            # Open or create lock file
            self._lock_fd = os.open(LOCK_FILE_PATH, os.O_RDWR | os.O_CREAT, 0o666)
        except Exception as e:
            logger.error(f"Failed to create lock file: {e}")
            self._lock_fd = None

    def _acquire_lock(self):
        """Acquire exclusive lock for writing."""
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
            except Exception as e:
                logger.error(f"Failed to acquire lock: {e}")

    def _release_lock(self):
        """Release the lock."""
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            except Exception as e:
                logger.error(f"Failed to release lock: {e}")

    @classmethod
    def initialize(cls) -> 'MetricsManager':
        """
        Initialize or connect to shared memory.
        Creates new shared memory if it doesn't exist.
        """
        if cls._shm is None:
            try:
                # Try to connect to existing shared memory
                cls._shm = shared_memory.SharedMemory(name=SHARED_MEMORY_NAME)
                cls._is_creator = False
                logger.info(f"Connected to existing shared memory: {SHARED_MEMORY_NAME}")
            except FileNotFoundError:
                # Create new shared memory
                cls._shm = shared_memory.SharedMemory(
                    name=SHARED_MEMORY_NAME,
                    create=True,
                    size=TOTAL_SIZE
                )
                cls._is_creator = True
                # Initialize with zeros
                cls._shm.buf[:TOTAL_SIZE] = b'\x00' * TOTAL_SIZE
                # Set initial timestamps
                current_period_start = get_current_period_start_kst().timestamp()
                prev_start, prev_end = get_previous_period_kst()
                struct.pack_into(HEADER_FORMAT, cls._shm.buf, 0,
                               prev_start.timestamp(), prev_end.timestamp(), current_period_start)
                logger.info(f"Created new shared memory: {SHARED_MEMORY_NAME} ({TOTAL_SIZE} bytes)")

        if cls._instance is None:
            cls._instance = cls()

        return cls._instance

    @classmethod
    def get_instance(cls) -> Optional['MetricsManager']:
        """Get the singleton instance, initializing if needed."""
        if cls._instance is None:
            return cls.initialize()
        return cls._instance

    def _find_or_allocate_slot(self) -> int:
        """Find existing slot for this PID or allocate a new one in CURRENT slots."""
        if self._shm is None:
            return -1

        # Look for existing slot with this PID or empty slot
        empty_slot = -1
        for i in range(MAX_WORKERS):
            offset = CURRENT_OFFSET + (i * SLOT_SIZE)
            slot_data = struct.unpack_from(SLOT_FORMAT, self._shm.buf, offset)
            slot_pid = int(slot_data[0])

            if slot_pid == self._pid:
                logger.info(f"Found existing slot {i} for PID {self._pid}")
                return i
            elif slot_pid == 0 and empty_slot == -1:
                empty_slot = i

        # Allocate empty slot
        if empty_slot != -1:
            offset = CURRENT_OFFSET + (empty_slot * SLOT_SIZE)
            # Initialize slot with PID and zeros
            struct.pack_into(SLOT_FORMAT, self._shm.buf, offset,
                           float(self._pid), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            logger.info(f"Allocated slot {empty_slot} for PID {self._pid}")
            return empty_slot

        logger.error(f"No available slots for PID {self._pid}")
        return -1

    def _get_header(self) -> tuple[float, float, float]:
        """Get header timestamps: (prev_start, prev_end, current_start)"""
        if self._shm is None:
            now = time.time()
            return (now, now, now)
        return struct.unpack_from(HEADER_FORMAT, self._shm.buf, 0)

    def _set_header(self, prev_start: float, prev_end: float, current_start: float):
        """Set header timestamps."""
        if self._shm is None:
            return
        struct.pack_into(HEADER_FORMAT, self._shm.buf, 0, prev_start, prev_end, current_start)

    def _should_rotate(self) -> bool:
        """Check if we should rotate metrics (current → previous)."""
        current_period_start = get_current_period_start_kst()
        current_period_timestamp = current_period_start.timestamp()
        _, _, stored_current_start = self._get_header()

        return stored_current_start < current_period_timestamp

    def _rotate_metrics(self):
        """Rotate current metrics to previous, then reset current."""
        if self._shm is None:
            return

        self._acquire_lock()
        try:
            # Double-check after acquiring lock (another worker might have rotated)
            if not self._should_rotate():
                return

            # Copy current slots to previous slots
            current_data = bytes(self._shm.buf[CURRENT_OFFSET:CURRENT_OFFSET + (MAX_WORKERS * SLOT_SIZE)])
            self._shm.buf[PREVIOUS_OFFSET:PREVIOUS_OFFSET + (MAX_WORKERS * SLOT_SIZE)] = current_data

            # Reset current slots (keep PIDs, zero out metrics)
            for i in range(MAX_WORKERS):
                offset = CURRENT_OFFSET + (i * SLOT_SIZE)
                slot_data = struct.unpack_from(SLOT_FORMAT, self._shm.buf, offset)
                slot_pid = slot_data[0]

                if slot_pid != 0:
                    struct.pack_into(SLOT_FORMAT, self._shm.buf, offset,
                                   slot_pid, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

            # Update header timestamps
            prev_start, prev_end = get_previous_period_kst()
            current_start = get_current_period_start_kst()
            self._set_header(prev_start.timestamp(), prev_end.timestamp(), current_start.timestamp())

            logger.info(f"Metrics rotated at {datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S')} KST")
        finally:
            self._release_lock()

    def _check_and_rotate(self):
        """Check if rotation is needed and perform if so."""
        if self._should_rotate():
            self._rotate_metrics()

    def _get_my_slot_data(self) -> tuple:
        """Get current metrics from this worker's CURRENT slot."""
        if self._shm is None or self._slot_index < 0:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        offset = CURRENT_OFFSET + (self._slot_index * SLOT_SIZE)
        return struct.unpack_from(SLOT_FORMAT, self._shm.buf, offset)

    def _set_my_slot_data(self, fire_time: float, fire_count: float,
                          plate_time: float, plate_count: float,
                          human_time: float, human_count: float):
        """Set metrics in this worker's CURRENT slot."""
        if self._shm is None or self._slot_index < 0:
            return

        offset = CURRENT_OFFSET + (self._slot_index * SLOT_SIZE)
        struct.pack_into(SLOT_FORMAT, self._shm.buf, offset,
                        float(self._pid), fire_time, fire_count,
                        plate_time, plate_count, human_time, human_count)

    def record_fire_detection(self, processing_time_ms: float):
        """Record fire detection processing time."""
        self._check_and_rotate()

        if self._shm is None or self._slot_index < 0:
            return

        self._acquire_lock()
        try:
            slot_data = self._get_my_slot_data()
            new_fire_time = slot_data[1] + processing_time_ms
            new_fire_count = slot_data[2] + 1

            self._set_my_slot_data(
                new_fire_time, new_fire_count,
                slot_data[3], slot_data[4],
                slot_data[5], slot_data[6]
            )
        finally:
            self._release_lock()
        logger.debug(f"[{self._worker_id}] Fire detection recorded: {processing_time_ms:.2f}ms")

    def record_plate_detection(self, processing_time_ms: float):
        """Record plate detection processing time."""
        self._check_and_rotate()

        if self._shm is None or self._slot_index < 0:
            return

        self._acquire_lock()
        try:
            slot_data = self._get_my_slot_data()
            new_plate_time = slot_data[3] + processing_time_ms
            new_plate_count = slot_data[4] + 1

            self._set_my_slot_data(
                slot_data[1], slot_data[2],
                new_plate_time, new_plate_count,
                slot_data[5], slot_data[6]
            )
        finally:
            self._release_lock()
        logger.debug(f"[{self._worker_id}] Plate detection recorded: {processing_time_ms:.2f}ms")

    def record_human_detection(self, processing_time_ms: float):
        """Record human detection processing time."""
        self._check_and_rotate()

        if self._shm is None or self._slot_index < 0:
            return

        self._acquire_lock()
        try:
            slot_data = self._get_my_slot_data()
            new_human_time = slot_data[5] + processing_time_ms
            new_human_count = slot_data[6] + 1

            self._set_my_slot_data(
                slot_data[1], slot_data[2],
                slot_data[3], slot_data[4],
                new_human_time, new_human_count
            )
        finally:
            self._release_lock()
        logger.debug(f"[{self._worker_id}] Human detection recorded: {processing_time_ms:.2f}ms")

    def _collect_slots(self, base_offset: int) -> tuple[Dict, Dict]:
        """Collect metrics from slots at given offset. Returns (per_worker, totals)."""
        per_worker = {}
        totals = {
            'fire_processing_time_ms': 0.0,
            'fire_call_count': 0,
            'plate_processing_time_ms': 0.0,
            'plate_call_count': 0,
            'human_processing_time_ms': 0.0,
            'human_call_count': 0,
        }

        for i in range(MAX_WORKERS):
            offset = base_offset + (i * SLOT_SIZE)
            slot_data = struct.unpack_from(SLOT_FORMAT, self._shm.buf, offset)
            slot_pid = int(slot_data[0])

            if slot_pid != 0:
                worker_key = f"worker-{slot_pid}"
                worker_metrics = {
                    'fire_processing_time_ms': slot_data[1],
                    'fire_call_count': int(slot_data[2]),
                    'plate_processing_time_ms': slot_data[3],
                    'plate_call_count': int(slot_data[4]),
                    'human_processing_time_ms': slot_data[5],
                    'human_call_count': int(slot_data[6]),
                }
                per_worker[worker_key] = worker_metrics

                totals['fire_processing_time_ms'] += slot_data[1]
                totals['fire_call_count'] += int(slot_data[2])
                totals['plate_processing_time_ms'] += slot_data[3]
                totals['plate_call_count'] += int(slot_data[4])
                totals['human_processing_time_ms'] += slot_data[5]
                totals['human_call_count'] += int(slot_data[6])

        return per_worker, totals

    def _calculate_averages(self, totals: Dict) -> Dict:
        """Calculate average processing times from totals."""
        return {
            'fire_avg_ms': (
                totals['fire_processing_time_ms'] / totals['fire_call_count']
                if totals['fire_call_count'] > 0 else 0.0
            ),
            'plate_avg_ms': (
                totals['plate_processing_time_ms'] / totals['plate_call_count']
                if totals['plate_call_count'] > 0 else 0.0
            ),
            'human_avg_ms': (
                totals['human_processing_time_ms'] / totals['human_call_count']
                if totals['human_call_count'] > 0 else 0.0
            ),
        }

    def get_aggregated_metrics(self) -> Dict[str, Any]:
        """
        Get aggregated metrics from the PREVIOUS (completed) period.
        This is the main API output - shows the last completed period's stats.
        """
        self._check_and_rotate()

        if self._shm is None:
            return self._create_empty_response()

        # Get previous period metrics
        per_worker, totals = self._collect_slots(PREVIOUS_OFFSET)
        averages = self._calculate_averages(totals)

        # Get period timestamps from header
        prev_start_ts, prev_end_ts, _ = self._get_header()
        prev_start = datetime.fromtimestamp(prev_start_ts, KST)
        prev_end = datetime.fromtimestamp(prev_end_ts, KST)
        current_time = datetime.now(KST)

        return {
            'per_worker': per_worker,
            'totals': totals,
            'averages': averages,
            'period_info': {
                'period_start': prev_start.strftime('%Y-%m-%d %H:%M:%S KST'),
                'period_end': prev_end.strftime('%Y-%m-%d %H:%M:%S KST'),
                'current_time': current_time.strftime('%Y-%m-%d %H:%M:%S KST'),
                'status': 'completed',
                'test_mode': TEST_MODE,
            },
            'worker_count': len(per_worker),
        }

    def get_current_metrics(self) -> Dict[str, Any]:
        """
        Get currently collecting metrics (not yet completed).
        Use this to see real-time collection status.
        """
        self._check_and_rotate()

        if self._shm is None:
            return self._create_empty_response()

        # Get current period metrics
        per_worker, totals = self._collect_slots(CURRENT_OFFSET)
        averages = self._calculate_averages(totals)

        # Get period info
        period_start = get_current_period_start_kst()
        period_end = get_next_reset_time_kst()
        current_time = datetime.now(KST)
        elapsed_seconds = (current_time - period_start).total_seconds()
        remaining_seconds = (period_end - current_time).total_seconds()

        return {
            'per_worker': per_worker,
            'totals': totals,
            'averages': averages,
            'period_info': {
                'period_start': period_start.strftime('%Y-%m-%d %H:%M:%S KST'),
                'period_end': period_end.strftime('%Y-%m-%d %H:%M:%S KST'),
                'current_time': current_time.strftime('%Y-%m-%d %H:%M:%S KST'),
                'elapsed_seconds': int(elapsed_seconds),
                'remaining_seconds': int(max(0, remaining_seconds)),
                'status': 'collecting',
                'test_mode': TEST_MODE,
            },
            'worker_count': len(per_worker),
        }

    def _create_empty_response(self) -> Dict[str, Any]:
        """Create empty response when metrics are not available."""
        prev_start, prev_end = get_previous_period_kst()
        current_time = datetime.now(KST)

        return {
            'per_worker': {},
            'totals': {
                'fire_processing_time_ms': 0.0,
                'fire_call_count': 0,
                'plate_processing_time_ms': 0.0,
                'plate_call_count': 0,
                'human_processing_time_ms': 0.0,
                'human_call_count': 0,
            },
            'averages': {
                'fire_avg_ms': 0.0,
                'plate_avg_ms': 0.0,
                'human_avg_ms': 0.0,
            },
            'period_info': {
                'period_start': prev_start.strftime('%Y-%m-%d %H:%M:%S KST'),
                'period_end': prev_end.strftime('%Y-%m-%d %H:%M:%S KST'),
                'current_time': current_time.strftime('%Y-%m-%d %H:%M:%S KST'),
                'status': 'no_data',
                'test_mode': TEST_MODE,
            },
            'worker_count': 0,
        }

    def force_reset(self):
        """Force an immediate rotation of metrics."""
        self._rotate_metrics()
        logger.info("Metrics force rotation triggered")

    @classmethod
    def cleanup(cls):
        """Clean up shared memory and lock file (call on application shutdown)."""
        # Clean up lock file descriptor
        if cls._instance is not None and hasattr(cls._instance, '_lock_fd') and cls._instance._lock_fd is not None:
            try:
                os.close(cls._instance._lock_fd)
                logger.info("Lock file descriptor closed")
            except Exception as e:
                logger.error(f"Error closing lock file: {e}")

        # Clean up shared memory
        if cls._shm is not None:
            try:
                cls._shm.close()
                if cls._is_creator:
                    cls._shm.unlink()
                    logger.info(f"Shared memory {SHARED_MEMORY_NAME} unlinked")
            except Exception as e:
                logger.error(f"Error cleaning up shared memory: {e}")
            cls._shm = None
            cls._instance = None


# Global accessor function for convenience
def get_metrics_manager() -> Optional[MetricsManager]:
    """Get the global MetricsManager instance."""
    return MetricsManager.get_instance()


