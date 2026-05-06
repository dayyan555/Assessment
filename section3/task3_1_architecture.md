# Task 3.1 - End-to-End Architecture

## System Architecture Diagram

```mermaid
flowchart TB
    subgraph Ingestion
        API[REST API Gateway<br/>POST /images]
        QUEUE[Message Queue<br/>Redis Streams / RabbitMQ]
    end

    subgraph OCR_Processing["OCR Processing"]
        OCR_WORKERS[OCR Worker Pool<br/>EasyOCR + Preprocessing<br/>4-6 stateless workers]
        IMG_STORE[Image Store<br/>S3 / MinIO]
    end

    subgraph NLP_Processing["NLP Processing"]
        SENT_STORE[Sentence Store<br/>PostgreSQL]
        CLASS_WORKERS[Classification Workers<br/>LangGraph + LLM<br/>Batch: 20 sentences/call]
    end

    subgraph Output
        RESULTS_DB[Results Database<br/>PostgreSQL]
        RETRIEVAL_API[Retrieval API<br/>GET /results/:id]
    end

    subgraph Monitoring
        METRICS[Metrics Collector<br/>Prometheus]
        ALERTS[Alert Manager<br/>PagerDuty / Slack]
        QUALITY[Quality Monitor<br/>Sample-based CER/WER<br/>on labeled holdout set]
        DASHBOARD[Grafana Dashboard<br/>CER trends, throughput,<br/>confidence distributions]
    end

    API -->|"202 Accepted + job_id"| QUEUE
    QUEUE -->|"dequeue task"| OCR_WORKERS
    OCR_WORKERS -->|"store original"| IMG_STORE
    OCR_WORKERS -->|"extracted sentences"| SENT_STORE
    SENT_STORE -->|"batch sentences"| CLASS_WORKERS
    CLASS_WORKERS -->|"classifications"| RESULTS_DB
    RESULTS_DB --> RETRIEVAL_API

    OCR_WORKERS -.->|"latency, error rate,<br/>confidence distribution"| METRICS
    CLASS_WORKERS -.->|"latency, 429 count,<br/>label distribution"| METRICS
    METRICS --> ALERTS
    METRICS --> DASHBOARD
    QUALITY -.->|"periodic sample audit"| OCR_WORKERS
    QUALITY -.->|"CER/WER degradation alert"| ALERTS
```

## Throughput Design: 500 images/hour

**Async processing architecture:**

- **Message Queue (Redis Streams or RabbitMQ):** Decouples image ingestion from processing. Clients receive an immediate `202 Accepted` response with a job ID and poll or subscribe for results. This prevents request timeouts and provides natural backpressure.
- **OCR Worker Pool:** 4-6 stateless OCR workers run in parallel, each capable of processing ~100-120 images/hour. Workers are horizontally scalable — adding workers linearly increases throughput without code changes.
- **Batch Classification:** Sentences from multiple images are accumulated and batched (up to 20 sentences per LLM API call) to minimize API round-trips. A 500-image/hour pipeline producing ~5 sentences/image = ~2,500 sentences/hour = ~125 batched API calls/hour, well within typical rate limits.
- **Backpressure mechanism:** Queue depth is monitored. When depth exceeds 100 items for more than 5 minutes, auto-scaling triggers additional workers. When depth drops below 20, excess workers are scaled down.
- **Idempotent processing:** Each job carries a unique ID. Workers check a deduplication table before processing to prevent duplicate work on redelivered messages.

## Two Likely Failure Points

### Failure Point 1: OCR Worker Crash

| Aspect | Detail |
|--------|--------|
| **Detection** | Worker health check endpoint (`/health`) polled every 10 seconds. Worker heartbeat written to Redis key with 30-second TTL. Messages unacknowledged after 120 seconds are moved to a dead-letter queue. Container orchestrator (Kubernetes) monitors pod liveness. |
| **Recovery** | On worker death: message is automatically requeued (RabbitMQ `basic.nack` or Redis visibility timeout expiry). Kubernetes restarts the crashed pod. Idempotent processing ensures reprocessed messages don't produce duplicate output in the results database. Dead-letter queue messages are retried up to 3 times before being flagged for manual review. |
| **Prevention** | Memory limits enforced per worker container (OOM kill protection). Graceful shutdown handler (`SIGTERM`) saves partial processing state and nacks in-progress messages. Input validation layer rejects corrupt images, oversized files (> 50MB), and unsupported formats before they reach workers. |

### Failure Point 2: LLM Rate Limiting (HTTP 429)

| Aspect | Detail |
|--------|--------|
| **Detection** | HTTP 429 response status code from LLM API. `X-RateLimit-Remaining` header monitoring when available. Prometheus counter for rate-limit events, with alert when count exceeds 10/minute. |
| **Recovery** | **Exponential backoff:** 1s → 2s → 4s → 8s → 16s → 32s → 60s max, with jitter. **Circuit breaker pattern:** After 3 consecutive 429 responses within 60 seconds, open the circuit for 120 seconds — queue classification tasks instead of calling the API. After 120 seconds, allow a single probe request. If it succeeds, close the circuit. If circuit remains open > 5 minutes, emit a critical alert for manual intervention. |
| **Prevention** | Client-side token bucket rate limiter (configured to stay 20% below the provider's stated limit). Request batching reduces total API calls by 10-20x compared to per-sentence calls. Priority queue ensures critical retries (missing-sentence repair from Section 2.2) are processed before new batches. |

## Real-Time OCR Quality Degradation Detection

**Approach: Sample-based CER/WER auditing against a human-labeled holdout set**

1. **Holdout set construction:** Maintain 50-100 human-transcribed images representative of production input distribution — varying handwriting quality, paper types, scanning conditions. Ground truth must be fidelity-locked (non-standard forms preserved verbatim).

2. **Periodic audit cycle:** Every hour, randomly select 5 images from the production processing queue. Run them through the OCR pipeline and compute CER and WER against holdout ground truth. Store results in a time-series database.

3. **Drift detection rules:**
   - **Gradual degradation:** Alert if 24-hour rolling mean CER increases by > 0.05 from the established baseline.
   - **Catastrophic failure:** Alert immediately if any single sample CER > 0.50.
   - **Input distribution shift:** Alert if the percentage of low-confidence regions (confidence < 0.4) exceeds 40% of total detected regions across sampled images.
   - **Source fidelity:** Alert if Source-Fidelity Score drops below 0.85 on samples containing known non-standard forms.

4. **Dashboard:** Grafana panels showing CER/WER trends over time, confidence score distributions, throughput per worker, error rates, queue depth, and per-category classification distribution drift.
