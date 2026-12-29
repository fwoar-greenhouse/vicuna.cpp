import { buildDashboardMetricsSnapshot, parsePrometheusText } from '$lib/utils/prometheus';
import { describe, expect, it } from 'vitest';

const SAMPLE_PROMETHEUS = `
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 4096
# HELP llamacpp:prompt_tokens_cached_total Number of prompt tokens reused from the cache
# TYPE llamacpp:prompt_tokens_cached_total counter
llamacpp:prompt_tokens_cached_total 12288
# HELP llamacpp:tokens_predicted_total Number of generation tokens processed
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total 512
# HELP llamacpp:predicted_tokens_seconds Average generation throughput in tokens/s
# TYPE llamacpp:predicted_tokens_seconds gauge
llamacpp:predicted_tokens_seconds 42.5
# HELP llamacpp:requests_processing Number of requests processing
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing 2
# HELP llamacpp:prompt_cache_ram_entries RAM prompt cache: Number of cached prompts in memory
# TYPE llamacpp:prompt_cache_ram_entries gauge
llamacpp:prompt_cache_ram_entries 4
# HELP llamacpp:prompt_cache_ram_bytes RAM prompt cache: Memory used by cached prompts in bytes
# TYPE llamacpp:prompt_cache_ram_bytes gauge
llamacpp:prompt_cache_ram_bytes 104857600
# HELP llamacpp:prompt_cache_disk_skips_total Disk prompt cache: Number of saves skipped by reason
# TYPE llamacpp:prompt_cache_disk_skips_total counter
llamacpp:prompt_cache_disk_skips_total{reason="lora"} 1
llamacpp:prompt_cache_disk_skips_total{reason="min_tokens"} 3
llamacpp:prompt_cache_disk_skips_total{reason="quota"} 0
# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft position
# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 40
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 85
`;

describe('parsePrometheusText', () => {
	it('parses counters, gauges, labels, help and types', () => {
		const series = parsePrometheusText(SAMPLE_PROMETHEUS);

		expect(series.length).toBe(12);

		const promptTotal = series.find((s) => s.name === 'prompt_tokens_total');

		expect(promptTotal).toMatchObject({
			name: 'prompt_tokens_total',
			rawName: 'llamacpp:prompt_tokens_total',
			type: 'counter',
			value: 4096
		});

		const minTokensSkip = series.find(
			(s) => s.name === 'prompt_cache_disk_skips_total' && s.labels.reason === 'min_tokens'
		);

		expect(minTokensSkip?.value).toBe(3);
	});
});

describe('buildDashboardMetricsSnapshot', () => {
	it('builds structured snapshot with sorted per-position speculative stats', () => {
		const series = parsePrometheusText(SAMPLE_PROMETHEUS);
		const snapshot = buildDashboardMetricsSnapshot(series, 1700000000);

		expect(snapshot.promptTokensTotal).toBe(4096);
		expect(snapshot.promptTokensCachedTotal).toBe(12288);
		expect(snapshot.predictedTokensTotal).toBe(512);
		expect(snapshot.predictedTokensPerSecond).toBe(42.5);
		expect(snapshot.requestsProcessing).toBe(2);
		expect(snapshot.ramCacheEntries).toBe(4);
		expect(snapshot.ramCacheBytes).toBe(104857600);
		expect(snapshot.diskCacheSkips).toEqual({ lora: 1, min_tokens: 3, quota: 0 });
		expect(snapshot.specAcceptedPerPos).toEqual([
			{ accepted: 85, position: 0 },
			{ accepted: 40, position: 1 }
		]);
		expect(snapshot.processStartUnix).toBe(1700000000);
	});
});
