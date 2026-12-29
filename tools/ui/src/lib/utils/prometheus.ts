import type { DashboardMetricsSnapshot, PrometheusMetricSeries } from '$lib/types/dashboard';

const METRIC_LINE_RE =
	/^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)$/;
const LABEL_PAIR_RE = /([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"/g;

function unescapeLabelValue(raw: string): string {
	return raw.replace(/\\n/g, '\n').replace(/\\"/g, '"').replace(/\\\\/g, '\\');
}

function parseLabels(rawLabels: string | undefined): Record<string, string> {
	const labels: Record<string, string> = {};

	if (!rawLabels) return labels;

	for (const match of rawLabels.matchAll(LABEL_PAIR_RE)) {
		labels[match[1]] = unescapeLabelValue(match[2]);
	}

	return labels;
}

function parseMetricNumber(raw: string): number {
	if (raw === 'NaN') return Number.NaN;

	if (raw === '+Inf' || raw === 'Inf') return Number.POSITIVE_INFINITY;

	if (raw === '-Inf') return Number.NEGATIVE_INFINITY;

	return Number(raw);
}

/**
 * Parse Prometheus text exposition format (version 0.0.4) into structured series.
 */
export function parsePrometheusText(text: string): PrometheusMetricSeries[] {
	const helpByName = new Map<string, string>();
	const typeByName = new Map<string, PrometheusMetricSeries['type']>();
	const series: PrometheusMetricSeries[] = [];

	for (const rawLine of text.split(/\r?\n/)) {
		const line = rawLine.trim();

		if (!line) continue;

		if (line.startsWith('# HELP ')) {
			const rest = line.slice('# HELP '.length);
			const spaceIdx = rest.indexOf(' ');

			if (spaceIdx > 0) {
				helpByName.set(rest.slice(0, spaceIdx), rest.slice(spaceIdx + 1).trim());
			}

			continue;
		}

		if (line.startsWith('# TYPE ')) {
			const rest = line.slice('# TYPE '.length);
			const spaceIdx = rest.indexOf(' ');

			if (spaceIdx > 0) {
				const rawName = rest.slice(0, spaceIdx);
				const kind = rest.slice(spaceIdx + 1).trim();

				if (
					kind === 'counter' ||
					kind === 'gauge' ||
					kind === 'histogram' ||
					kind === 'summary' ||
					kind === 'untyped'
				) {
					typeByName.set(rawName, kind);
				}
			}

			continue;
		}

		if (line.startsWith('#')) continue;

		const match = line.match(METRIC_LINE_RE);

		if (!match) continue;

		const rawName = match[1];
		const labels = parseLabels(match[2]);
		const value = parseMetricNumber(match[3]);
		const name = rawName.startsWith('llamacpp:') ? rawName.slice('llamacpp:'.length) : rawName;

		series.push({
			help: helpByName.get(rawName) ?? '',
			labels,
			name,
			rawName,
			type: typeByName.get(rawName) ?? 'untyped',
			value
		});
	}

	return series;
}

/**
 * Convert parsed Prometheus series into a typed dashboard snapshot.
 */
export function buildDashboardMetricsSnapshot(
	series: PrometheusMetricSeries[],
	processStartUnix: number | null = null
): DashboardMetricsSnapshot {
	const scalar = new Map<string, number>();
	const diskCacheSkips: Record<string, number> = {};
	const specAcceptedPerPos: Array<{ accepted: number; position: number }> = [];

	for (const entry of series) {
		const labelKeys = Object.keys(entry.labels);

		if (labelKeys.length === 0) {
			if (Number.isFinite(entry.value)) {
				scalar.set(entry.name, entry.value);
			}

			continue;
		}

		if (entry.name === 'prompt_cache_disk_skips_total' && entry.labels.reason) {
			diskCacheSkips[entry.labels.reason] = Number.isFinite(entry.value) ? entry.value : 0;
		} else if (
			entry.name === 'spec_decode_num_accepted_tokens_per_pos_total' &&
			entry.labels.position !== undefined
		) {
			const position = Number(entry.labels.position);

			if (Number.isFinite(position) && Number.isFinite(entry.value)) {
				specAcceptedPerPos.push({ accepted: entry.value, position });
			}
		}
	}

	specAcceptedPerPos.sort((a, b) => a.position - b.position);

	const get = (name: string): number => scalar.get(name) ?? 0;

	return {
		avgBusySlotsPerDecode: get('n_busy_slots_per_decode'),
		diskCacheBytes: get('prompt_cache_disk_bytes'),
		diskCacheEvictions: get('prompt_cache_disk_evictions_total'),
		diskCacheFiles: get('prompt_cache_disk_files'),
		diskCacheLoadBytes: get('prompt_cache_disk_load_bytes_total'),
		diskCacheLoads: get('prompt_cache_disk_loads_total'),
		diskCacheLoadSeconds: get('prompt_cache_disk_load_seconds_total'),
		diskCacheSaveBytes: get('prompt_cache_disk_save_bytes_total'),
		diskCacheSaves: get('prompt_cache_disk_saves_total'),
		diskCacheSaveSeconds: get('prompt_cache_disk_save_seconds_total'),
		diskCacheSkips,
		kvPreemptedTokensTotal: get('kv_preempted_tokens_total'),
		kvPreemptionsTotal: get('kv_preemptions_total'),
		nDecodeTotal: get('n_decode_total'),
		nTokensMax: get('n_tokens_max'),
		predictedSecondsTotal: get('tokens_predicted_seconds_total'),
		predictedTokensPerSecond: get('predicted_tokens_seconds'),
		predictedTokensTotal: get('tokens_predicted_total'),
		processStartUnix,
		promptSecondsTotal: get('prompt_seconds_total'),
		promptTokensCachedTotal: get('prompt_tokens_cached_total'),
		promptTokensPerSecond: get('prompt_tokens_seconds'),
		promptTokensTotal: get('prompt_tokens_total'),
		ramCacheBytes: get('prompt_cache_ram_bytes'),
		ramCacheEntries: get('prompt_cache_ram_entries'),
		ramCacheLimitBytes: get('prompt_cache_ram_limit_bytes'),
		ramCacheTokens: get('prompt_cache_ram_tokens'),
		rawSeries: series,
		requestsDeferred: get('requests_deferred'),
		requestsProcessing: get('requests_processing'),
		specAcceptedPerPos,
		specAcceptedTokensTotal: get('spec_decode_num_accepted_tokens_total'),
		specDraftsTotal: get('spec_decode_num_drafts_total'),
		specDraftTokensTotal: get('spec_decode_num_draft_tokens_total')
	};
}
