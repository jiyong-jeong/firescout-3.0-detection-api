"""
Enhanced logging system with file and console output
"""
import os
import sys
import json
import logging
import logging.handlers
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
from pythonjsonlogger import jsonlogger


class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """Custom JSON formatter with additional fields"""
    
    def add_fields(self, log_record, record, message_dict):
        super(CustomJsonFormatter, self).add_fields(log_record, record, message_dict)
        log_record['timestamp'] = datetime.utcnow().isoformat()
        log_record['level'] = record.levelname
        log_record['module'] = record.module
        log_record['function'] = record.funcName
        
        # Add custom fields if present
        if hasattr(record, 'req'):
            log_record['req'] = record.req
        if hasattr(record, 'res'):
            log_record['res'] = record.res


class ConsoleFormatter(logging.Formatter):
    """Console formatter with color support and cleaner output"""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
        'RESET': '\033[0m'      # Reset
    }
    
    def __init__(self, use_colors: bool = True):
        super().__init__()
        self.use_colors = use_colors and sys.stdout.isatty()
        
    def format(self, record):
        # Format time
        time_str = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S')
        
        # Get color for level
        color = self.COLORS.get(record.levelname, '') if self.use_colors else ''
        reset = self.COLORS['RESET'] if self.use_colors else ''
        
        # Format level name with fixed width
        level = f"{record.levelname:8}"
        
        # Build message
        msg = record.getMessage()
        
        # Add request/response info if present
        extras = []
        if hasattr(record, 'req'):
            extras.append(f"REQ: {record.req}")
        if hasattr(record, 'res'):
            extras.append(f"RES: {record.res}")
        
        if extras:
            msg += " | " + " | ".join(extras)
        
        # Format final message
        return f"{time_str} {color}{level}{reset} [{record.module}:{record.funcName}] {msg}"


class LoggerManager:
    """Centralized logger management"""
    
    def __init__(self):
        self.loggers = {}
        self.log_dir = None
        
    def setup_logger(
        self,
        name: str,
        level: str = "INFO",
        console: bool = True,
        file: bool = True,
        json_format: bool = False,
        max_bytes: int = 10 * 1024 * 1024,  # 10MB
        backup_count: int = 5
    ) -> logging.Logger:
        """
        Setup a logger with console and file handlers
        
        Args:
            name: Logger name
            level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            console: Enable console output
            file: Enable file output
            json_format: Use JSON format for logs
            max_bytes: Max size for log file before rotation
            backup_count: Number of backup files to keep
        """
        
        # Create logger
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, level.upper()))
        logger.handlers = []  # Clear existing handlers
        
        # Console handler
        if console:
            console_handler = logging.StreamHandler(sys.stdout)
            if json_format:
                console_handler.setFormatter(CustomJsonFormatter())
            else:
                console_handler.setFormatter(ConsoleFormatter())
            logger.addHandler(console_handler)
        
        # File handler with rotation
        if file:
            try:
                if self.log_dir is None:
                    self.log_dir = Path("/tmp/logs")
                    self.log_dir.mkdir(exist_ok=True)
                
                log_file = self.log_dir / f"{name}.log"
                file_handler = logging.handlers.RotatingFileHandler(
                    log_file,
                    maxBytes=max_bytes,
                    backupCount=backup_count
                )
                
                # Always use JSON format for files
                file_handler.setFormatter(CustomJsonFormatter())
                logger.addHandler(file_handler)
            except PermissionError:
                # Skip file logging if no permissions
                pass
        
        self.loggers[name] = logger
        return logger
    
    def get_logger(self, name: str) -> logging.Logger:
        """Get or create a logger"""
        if name not in self.loggers:
            return self.setup_logger(name)
        return self.loggers[name]


# Global logger manager
logger_manager = LoggerManager()

# Setup main logger
log_level = os.getenv("LOG_LEVEL", "INFO")
use_json_console = os.getenv("LOG_JSON_CONSOLE", "false").lower() == "true"

logger = logger_manager.setup_logger(
    "firescout",
    level=log_level,
    console=True,
    file=True,
    json_format=use_json_console
)

# Setup specialized loggers
http_logger = logger_manager.setup_logger(
    "http",
    level=log_level,
    console=True,
    file=True,
    json_format=use_json_console
)

inference_logger = logger_manager.setup_logger(
    "inference",
    level=log_level,
    console=True,
    file=True,
    json_format=use_json_console
)

cloud_logger = logger_manager.setup_logger(
    "cloud",
    level=log_level,
    console=True,
    file=True,
    json_format=use_json_console
)

# Disable noisy loggers
logging.getLogger("uvicorn.access").disabled = True
logging.getLogger("multipart").setLevel(logging.WARNING)  # Reduce multipart noise
logging.getLogger("PIL").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.WARNING)


def log_http_request(method: str, url: str, status_code: Optional[int] = None, **kwargs):
    """Log HTTP request with structured data"""
    extra = {
        'req': {
            'method': method,
            'url': url
        }
    }
    
    if status_code is not None:
        extra['res'] = {'status_code': status_code}
    
    extra.update(kwargs)
    
    if status_code and status_code >= 400:
        http_logger.error(f"{method} {url} - {status_code}", extra=extra)
    else:
        http_logger.info(f"{method} {url} - {status_code or 'pending'}", extra=extra)


def log_inference(
    model: str,
    inference_time: float,
    detections: Dict[str, int],
    device: str,
    **kwargs
):
    """Log inference results with structured data"""
    extra = {
        'model': model,
        'inference_time_ms': inference_time,
        'detections': detections,
        'device': device
    }
    extra.update(kwargs)
    
    inference_logger.info(
        f"{model} inference completed in {inference_time:.1f}ms on {device}",
        extra=extra
    )


def log_cloud_event(
    event_type: str,
    success: bool,
    camera_uuid: str,
    **kwargs
):
    """Log cloud service events"""
    extra = {
        'event_type': event_type,
        'success': success,
        'camera_uuid': camera_uuid
    }
    extra.update(kwargs)
    
    if success:
        cloud_logger.info(f"Cloud {event_type} successful for camera {camera_uuid}", extra=extra)
    else:
        cloud_logger.error(f"Cloud {event_type} failed for camera {camera_uuid}", extra=extra)


# Export convenience functions
__all__ = [
    'logger',
    'http_logger', 
    'inference_logger',
    'cloud_logger',
    'logger_manager',
    'log_http_request',
    'log_inference',
    'log_cloud_event'
]