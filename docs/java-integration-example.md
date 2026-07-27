# Java AI-Box Integration Guide for Detection API v2

## 1. 새로운 통합 엔드포인트 사용 (/process)

### 1.1 응답 DTO 정의

```java
// ProcessResponse.java
import lombok.Data;
import com.fasterxml.jackson.annotation.JsonProperty;

@Data
public class ProcessResponse {
    private boolean success;
    
    @JsonProperty("camera_uuid")
    private String cameraUuid;
    
    private String filename;
    
    @JsonProperty("image_size_mb")
    private double imageSizeMb;
    
    @JsonProperty("fire_confidence")
    private double fireConfidence;
    
    @JsonProperty("smoke_confidence")
    private double smokeConfidence;
    
    private DetectionCounts detections;
    private ProcessingTiming timing;
    private String device;
    
    @JsonProperty("cloud_queued")
    private boolean cloudQueued;
    
    @Data
    public static class DetectionCounts {
        private int fire;
        private int smoke;
        private int persons;
        private int plates;
    }
    
    @Data
    public static class ProcessingTiming {
        @JsonProperty("inference_ms")
        private int inferenceMs;
        
        @JsonProperty("anonymization_ms")
        private int anonymizationMs;
        
        @JsonProperty("total_ms")
        private int totalMs;
    }
}
```

### 1.2 새로운 Inference Service 구현

```java
// EnhancedInferenceService.java
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.http.MediaType;
import org.springframework.http.client.MultipartBodyBuilder;
import org.springframework.web.reactive.function.BodyInserters;
import reactor.core.publisher.Mono;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;

@Slf4j
@Service
@RequiredArgsConstructor
public class EnhancedInferenceService {
    
    private final WebClient webClient;
    private final AppConfig config;
    
    /**
     * 새로운 통합 처리 엔드포인트 호출
     * 화재감지 + 익명화 + 클라우드 전송을 한 번에 처리
     */
    public Mono<ProcessResponse> processImageAsync(
            byte[] imageData, 
            String cameraUuid,
            boolean sendToCloud) {
        
        MultipartBodyBuilder builder = new MultipartBodyBuilder();
        builder.part("file", imageData)
                .filename("image.jpg")
                .contentType(MediaType.IMAGE_JPEG);
        builder.part("camera_uuid", cameraUuid);
        builder.part("send_to_cloud", String.valueOf(sendToCloud));
        
        return webClient.post()
                .uri("/process")
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(BodyInserters.fromMultipartData(builder.build()))
                .retrieve()
                .bodyToMono(ProcessResponse.class)
                .doOnSuccess(response -> {
                    log.info("Process response: camera={}, fire={}, smoke={}, cloud_queued={}",
                            cameraUuid, 
                            response.getFireConfidence(),
                            response.getSmokeConfidence(),
                            response.isCloudQueued());
                })
                .doOnError(error -> {
                    log.error("Process request failed for camera {}: {}", 
                            cameraUuid, error.getMessage());
                });
    }
    
    /**
     * 동기 버전 (필요시)
     */
    public ProcessResponse processImage(
            byte[] imageData, 
            String cameraUuid,
            boolean sendToCloud) {
        return processImageAsync(imageData, cameraUuid, sendToCloud).block();
    }
}
```

### 1.3 WebClient 설정

```java
// WebClientConfig.java
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.http.client.reactive.ReactorClientHttpConnector;
import reactor.netty.http.client.HttpClient;
import reactor.netty.resources.ConnectionProvider;
import java.time.Duration;

@Configuration
public class WebClientConfig {
    
    @Bean
    public WebClient inferenceWebClient(AppConfig config) {
        // Connection pool 설정
        ConnectionProvider provider = ConnectionProvider.builder("inference-pool")
                .maxConnections(50)
                .maxIdleTime(Duration.ofSeconds(20))
                .maxLifeTime(Duration.ofSeconds(60))
                .pendingAcquireTimeout(Duration.ofSeconds(60))
                .evictInBackground(Duration.ofSeconds(120))
                .build();
        
        HttpClient httpClient = HttpClient.create(provider)
                .responseTimeout(Duration.ofSeconds(30));
        
        return WebClient.builder()
                .baseUrl(config.getInferenceApiUrl()) // "http://localhost:9999"
                .clientConnector(new ReactorClientHttpConnector(httpClient))
                .codecs(configurer -> configurer
                        .defaultCodecs()
                        .maxInMemorySize(10 * 1024 * 1024)) // 10MB
                .build();
    }
}
```

## 2. EnhancedRtspImageProcessor 수정

```java
// EnhancedRtspImageProcessor.java
@Slf4j
@Component
@RequiredArgsConstructor
public class EnhancedRtspImageProcessor {
    
    private final EnhancedInferenceService inferenceService;
    private final AppConfig config;
    
    private void consumeImages() {
        while (running) {
            try {
                ImageData imageData = imageQueue.poll(100, TimeUnit.MILLISECONDS);
                if (imageData == null) continue;
                
                // 새로운 통합 API 호출 (비동기, 논블로킹)
                inferenceService.processImageAsync(
                        imageData.getImageBytes(),
                        imageData.getCameraUuid(),
                        true  // 클라우드 전송 활성화
                )
                .subscribe(
                    response -> {
                        // 성공 처리
                        if (response.isSuccess()) {
                            log.info("Detection processed: camera={}, fire={:.3f}, smoke={:.3f}, " +
                                    "inference_time={}ms, cloud_queued={}",
                                    response.getCameraUuid(),
                                    response.getFireConfidence(),
                                    response.getSmokeConfidence(),
                                    response.getTiming().getInferenceMs(),
                                    response.isCloudQueued());
                            
                            // 통계 업데이트
                            if (response.getFireConfidence() > config.getFireThreshold() ||
                                response.getSmokeConfidence() > config.getSmokeThreshold()) {
                                detectionCount.incrementAndGet();
                            }
                        }
                    },
                    error -> {
                        // 에러 처리
                        log.error("Failed to process image for camera {}: {}",
                                imageData.getCameraUuid(), error.getMessage());
                        errorCount.incrementAndGet();
                    }
                );
                
                // Consumer는 바로 다음 이미지 처리 (블로킹 없음)
                consumedCount.incrementAndGet();
                
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            } catch (Exception e) {
                log.error("Error in image consumer", e);
            }
        }
    }
}
```

## 3. 기존 서비스 마이그레이션

### 3.1 점진적 마이그레이션 전략

```java
// MigrationInferenceService.java
@Slf4j
@Service
@RequiredArgsConstructor
public class MigrationInferenceService {
    
    private final EnhancedInferenceService enhancedService;
    private final LegacyInferenceService legacyService;
    private final FeatureToggle featureToggle;
    
    public void processDetection(byte[] imageData, String cameraUuid) {
        if (featureToggle.isNewApiEnabled()) {
            // 새로운 API 사용
            enhancedService.processImageAsync(imageData, cameraUuid, true)
                    .subscribe();
        } else {
            // 기존 방식 유지
            InferenceResult result = legacyService.detectFireAndSmoke(imageData);
            if (shouldSendToCloud(result)) {
                // 기존 클라우드 전송 로직
                sendToCloudLegacy(imageData, cameraUuid, result);
            }
        }
    }
}
```

### 3.2 Feature Toggle 설정

```yaml
# application.yml
feature:
  toggle:
    new-inference-api:
      enabled: true  # 새 API 활성화
      rollout-percentage: 100  # 100% 트래픽을 새 API로

inference:
  api:
    url: http://localhost:9999
    timeout: 30s
    retry:
      max-attempts: 3
      backoff: 1s
```

## 4. 모니터링 및 로깅

```java
// InferenceMetrics.java
@Component
@RequiredArgsConstructor
public class InferenceMetrics {
    
    private final MeterRegistry meterRegistry;
    
    public void recordProcessingTime(String endpoint, long milliseconds) {
        meterRegistry.timer("inference.processing.time", 
                "endpoint", endpoint)
                .record(Duration.ofMillis(milliseconds));
    }
    
    public void recordDetection(String type, double confidence) {
        meterRegistry.gauge("inference.detection.confidence",
                Tags.of("type", type), confidence);
    }
    
    public void incrementCloudQueued() {
        meterRegistry.counter("inference.cloud.queued").increment();
    }
}
```

## 5. 에러 처리 및 재시도

```java
// ResilientInferenceService.java
@Service
public class ResilientInferenceService {
    
    private final WebClient webClient;
    private final RetryBackoffSpec retrySpec;
    
    public ResilientInferenceService(WebClient webClient) {
        this.webClient = webClient;
        this.retrySpec = Retry.backoff(3, Duration.ofSeconds(1))
                .maxBackoff(Duration.ofSeconds(10))
                .filter(throwable -> throwable instanceof WebClientResponseException)
                .doAfterRetry(retrySignal -> 
                    log.warn("Retry attempt {} for inference API", 
                            retrySignal.totalRetries()));
    }
    
    public Mono<ProcessResponse> processWithRetry(
            byte[] imageData, 
            String cameraUuid) {
        
        return processImage(imageData, cameraUuid)
                .retryWhen(retrySpec)
                .onErrorResume(error -> {
                    log.error("All retry attempts failed for camera {}", 
                            cameraUuid, error);
                    // Fallback 처리
                    return Mono.just(createFallbackResponse(cameraUuid));
                });
    }
}
```

## 6. 통합 테스트

```java
// InferenceIntegrationTest.java
@SpringBootTest
@AutoConfigureMockMvc
public class InferenceIntegrationTest {
    
    @Autowired
    private EnhancedInferenceService inferenceService;
    
    @Test
    public void testProcessEndpoint() throws IOException {
        // 테스트 이미지 로드
        byte[] testImage = Files.readAllBytes(
                Paths.get("src/test/resources/test-fire.jpg"));
        
        // API 호출
        ProcessResponse response = inferenceService.processImage(
                testImage, "test-camera-001", false);
        
        // 검증
        assertThat(response.isSuccess()).isTrue();
        assertThat(response.getFireConfidence()).isGreaterThan(0.0);
        assertThat(response.getTiming().getInferenceMs()).isGreaterThan(0);
        assertThat(response.getDevice()).isIn("cuda", "mps", "cpu");
    }
}
```

## 7. 주요 변경사항 요약

### 기존 방식
```
Camera → Box → Python(/inference) → Box → Python(/anonymization) → Box → Cloud
```

### 새로운 방식
```
Camera → Box → Python(/process) → Cloud (직접)
                     ↓
                Box (경량 응답만 수신)
```

### 장점
1. **네트워크 호출 감소**: 3회 → 1회
2. **대역폭 절약**: 이미지 1회만 전송
3. **Consumer 스레드 논블로킹**: 비동기 처리
4. **단순화된 로직**: 모든 처리가 Python에서 완료

이 구조로 변경하면 AI-Box의 성능이 크게 향상되고, 전체 시스템의 효율성이 개선됩니다.