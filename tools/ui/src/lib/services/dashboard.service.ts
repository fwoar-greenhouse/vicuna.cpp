import { base } from '$app/paths';
import { API_SLOTS } from '$lib/constants';
import type { ApiLlamaCppServerProps, ApiSlotData } from '$lib/types/api';
import type {
	DashboardEndpointSupport,
	DashboardHealthStatus,
	DashboardMetricsSnapshot
} from '$lib/types/dashboard';
import { ApiError, apiFetchWithParams } from '$lib/utils/api-fetch';
import { getAuthHeaders } from '$lib/utils/api-headers';
import { buildDashboardMetricsSnapshot, parsePrometheusText } from '$lib/utils/prometheus';

export interface DashboardHealthResult {
	message: string | null;
	status: DashboardHealthStatus;
}

export interface DashboardSlotsResult {
	slots: ApiSlotData[];
	status: DashboardEndpointSupport;
}

export interface DashboardMetricsResult {
	metrics: DashboardMetricsSnapshot | null;
	status: DashboardEndpointSupport;
}

function buildUrl(path: string, params: Record<string, string>): string {
	const search = new URLSearchParams();

	for (const [key, value] of Object.entries(params)) {
		if (value !== '') {
			search.set(key, value);
		}
	}

	const qs = search.toString();

	return qs ? `${base}${path}?${qs}` : `${base}${path}`;
}

/**
 * DashboardService - Stateless telemetry fetchers for the live server dashboard
 *
 * Queries /health, /props, /slots, and /metrics (with reset=false so Prometheus
 * scrape buckets are not disrupted). Supports both single-model and router modes.
 */
export class DashboardService {
	static async fetchHealth(): Promise<DashboardHealthResult> {
		try {
			const response = await fetch(`${base}/health`, {
				headers: getAuthHeaders()
			});

			if (response.status === 503) {
				let message = 'Model is loading';

				try {
					const data = (await response.json()) as { error?: { message?: string } };

					if (data?.error?.message) {
						message = data.error.message;
					}
				} catch {
					// keep fallback message
				}

				return { message, status: 'loading' };
			}

			if (!response.ok) {
				return {
					message: `HTTP ${response.status} ${response.statusText}`,
					status: 'error'
				};
			}

			return { message: null, status: 'ok' };
		} catch (error) {
			return {
				message: error instanceof Error ? error.message : String(error),
				status: 'error'
			};
		}
	}

	static async fetchMetrics(modelId?: string): Promise<DashboardMetricsResult> {
		const params: Record<string, string> = { reset: 'false' };

		if (modelId) {
			params.autoload = 'false';
			params.model = modelId;
		}

		try {
			const response = await fetch(buildUrl('/metrics', params), {
				headers: getAuthHeaders()
			});

			if (response.status === 501 || response.status === 404) {
				return { metrics: null, status: 'disabled' };
			}

			if (!response.ok) {
				return { metrics: null, status: 'error' };
			}

			const startHeader = response.headers.get('Process-Start-Time-Unix');
			const startParsed = startHeader ? Number(startHeader) : Number.NaN;
			const processStartUnix = Number.isFinite(startParsed) ? startParsed : null;
			const text = await response.text();
			const series = parsePrometheusText(text);

			return {
				metrics: buildDashboardMetricsSnapshot(series, processStartUnix),
				status: 'available'
			};
		} catch {
			return { metrics: null, status: 'error' };
		}
	}

	static async fetchProps(modelId?: string): Promise<ApiLlamaCppServerProps | null> {
		const params: Record<string, string> = { autoload: 'false' };

		if (modelId) {
			params.model = modelId;
		}

		try {
			return await apiFetchWithParams<ApiLlamaCppServerProps>('./props', params, {
				authOnly: true
			});
		} catch {
			return null;
		}
	}

	static async fetchSlots(modelId?: string): Promise<DashboardSlotsResult> {
		const params: Record<string, string> = {};

		if (modelId) {
			params.autoload = 'false';
			params.model = modelId;
		}

		try {
			const slots = await apiFetchWithParams<ApiSlotData[]>(API_SLOTS.LIST, params, {
				authOnly: true
			});

			return {
				slots: Array.isArray(slots) ? slots : [],
				status: 'available'
			};
		} catch (error) {
			if (error instanceof ApiError && (error.status === 501 || error.status === 404)) {
				return { slots: [], status: 'disabled' };
			}

			return { slots: [], status: 'error' };
		}
	}
}
