import type { ApiLlamaCppServerProps, ApiServerMemory, ApiSlotData } from './api';

export type DashboardHealthStatus = 'ok' | 'loading' | 'sleeping' | 'error' | 'unknown';

export type DashboardEndpointSupport = 'available' | 'disabled' | 'error' | 'unknown';

export interface PrometheusMetricSeries {
	help: string;
	labels: Record<string, string>;
	name: string;
	rawName: string;
	type: 'counter' | 'gauge' | 'histogram' | 'summary' | 'untyped';
	value: number;
}

export interface DashboardMetricsSnapshot {
	avgBusySlotsPerDecode: number;
	diskCacheBytes: number;
	diskCacheEvictions: number;
	diskCacheFiles: number;
	diskCacheLoadBytes: number;
	diskCacheLoads: number;
	diskCacheLoadSeconds: number;
	diskCacheSaveBytes: number;
	diskCacheSaves: number;
	diskCacheSaveSeconds: number;
	diskCacheSkips: Record<string, number>;
	kvPreemptedTokensTotal: number;
	kvPreemptionsTotal: number;
	nDecodeTotal: number;
	nTokensMax: number;
	predictedSecondsTotal: number;
	predictedTokensPerSecond: number;
	predictedTokensTotal: number;
	processStartUnix: number | null;
	promptSecondsTotal: number;
	promptTokensCachedTotal: number;
	promptTokensPerSecond: number;
	promptTokensTotal: number;
	ramCacheBytes: number;
	ramCacheEntries: number;
	ramCacheLimitBytes: number;
	ramCacheTokens: number;
	rawSeries: PrometheusMetricSeries[];
	requestsDeferred: number;
	requestsProcessing: number;
	specAcceptedPerPos: Array<{ accepted: number; position: number }>;
	specAcceptedTokensTotal: number;
	specDraftTokensTotal: number;
	specDraftsTotal: number;
}

export interface DashboardSample {
	activeSlots: number;
	deferredRequests: number;
	genTps: number;
	kvOccupancyPct: number;
	promptTps: number;
	timestamp: number;
}

export interface DashboardModelMemorySummary {
	effective: ApiServerMemory | null;
	max: ApiServerMemory | null;
	min: ApiServerMemory | null;
	status: string;
}

export interface DashboardSlotNextToken {
	has_new_line: boolean;
	has_next_token: boolean;
	n_decoded: number;
	n_remain: number;
}

export interface DashboardSnapshot {
	health: DashboardHealthStatus;
	healthMessage: string | null;
	metrics: DashboardMetricsSnapshot | null;
	metricsStatus: DashboardEndpointSupport;
	props: ApiLlamaCppServerProps | null;
	slots: ApiSlotData[];
	slotsStatus: DashboardEndpointSupport;
	timestamp: number;
}
