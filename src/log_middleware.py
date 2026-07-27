"""
Enhanced HTTP logging middleware
"""
import time
import json
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from src.logger import http_logger, log_http_request


class LogMiddleware(BaseHTTPMiddleware):
    """HTTP request/response logging middleware"""
    
    async def dispatch(self, request: Request, call_next):
        # Skip logging for health checks
        if request.url.path in ["/health", "/docs", "/openapi.json", "/favicon.ico"]:
            return await call_next(request)
        
        # Start timing
        start_time = time.time()
        
        # Log incoming request
        request_data = {
            "method": request.method,
            "url": str(request.url),
            "path": request.url.path,
            "query": dict(request.query_params),
            "headers": {
                k: v for k, v in request.headers.items() 
                if k.lower() not in ["authorization", "cookie"]  # Hide sensitive headers
            },
            "client": f"{request.client.host}:{request.client.port}" if request.client else None
        }
        
        # Log request start
        http_logger.debug(f"Incoming {request.method} {request.url.path}", extra={"req": request_data})
        
        # Process request
        response = await call_next(request)
        
        # Calculate processing time
        process_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Log completed request
        log_http_request(
            method=request.method,
            url=str(request.url),
            status_code=response.status_code,
            process_time_ms=round(process_time, 2),
            path=request.url.path
        )
        
        # Add custom header with processing time
        response.headers["X-Process-Time"] = str(round(process_time, 2))
        
        return response