/**
 * dashboardStore - Reactive live server telemetry store for /dashboard
 *
 * Polls /health, /slots, /metrics?reset=false, and /props while the dashboard
 * is mounted, maintains a rolling history window for sparklines, and computes
 * instantaneous decode/prompt throughput from Prometheus counter deltas (with
 * per-slot timings fallback when --metrics is disabled).
 */

import { DashboardService } from '$lib/services/dashboard.service';
import { modelsStore } from '$lib/stores/models/index.svelte';
import { serverStore } from '$lib/stores/server.svelte';
import type { ApiLlamaCppServerProps, ApiSlotData } from '$lib/types/api';
import type {
	DashboardEndpointSupport,
	DashboardHealthStatus,
	DashboardMetricsSnapshot,
	DashboardSample,
	DashboardSlotNextToken
} from '$lib/types/dashboard';

const MAX_HISTORY_SAMPLES = 60;
const PROPS_REFRESH_TICKS = 10;

export function getSlotNextToken(slot: ApiSlotData): DashboardSlotNextToken | null {
	if (!slot.next_token) return null;

	if (Array.isArray(slot.next_token)) {
		return slot.next_token[0] ?? null;
	}

	return slot.next_token;
}

export function getSlotTokensUsed(slot: ApiSlotData): number {
	const next = getSlotNextToken(slot);
	const cachedTokens = slot.n_tokens_cached ?? slot.n_prompt_tokens ?? 0;
	const decoded = slot.is_processing ? (next?.n_decoded ?? 0) : 0;

	return Math.max(cachedTokens, (slot.n_prompt_tokens ?? 0) + decoded);
}

class DashboardStore {
	activeProps = $state<ApiLlamaCppServerProps | null>(null);
	health = $state<DashboardHealthStatus>('unknown');
	healthMessage = $state<string | null>(null);
	history = $state<DashboardSample[]>([]);
	isPolling = $state(false);
	isRefreshing = $state(false);
	lastError = $state<string | null>(null);
	lastUpdatedAt = $state<number | null>(null);
	metrics = $state<DashboardMetricsSnapshot | null>(null);
	metricsStatus = $state<DashboardEndpointSupport>('unknown');
	pollIntervalMs = $state(1000);
	selectedModelId = $state<string | null>(null);
	slots = $state<ApiSlotData[]>([]);
	slotsStatus = $state<DashboardEndpointSupport>('unknown');

	private inFlight = false;
	private pollTimer: ReturnType<typeof setTimeout> | null = null;
	private prevMetrics: DashboardMetricsSnapshot | null = null;
	private prevPollTime: number | null = null;
	private tickCount = 0;

	get activeSlotsCount(): number {
		if (this.slots.length > 0) {
			return this.slots.filter((slot) => slot.is_processing).length;
		}

		return this.metrics?.requestsProcessing ?? 0;
	}

	get effectiveProps(): ApiLlamaCppServerProps | null {
		return this.activeProps ?? serverStore.props;
	}

	get kvOccupancyPct(): number {
		if (this.slots.length === 0) return 0;

		let totalCtx = 0;
		let totalUsed = 0;

		for (const slot of this.slots) {
			if (slot.n_ctx > 0) {
				totalCtx += slot.n_ctx;
				totalUsed += Math.min(slot.n_ctx, getSlotTokensUsed(slot));
			}
		}

		return totalCtx > 0 ? Math.min(100, (totalUsed / totalCtx) * 100) : 0;
	}

	get latestSample(): DashboardSample | null {
		return this.history.length > 0 ? this.history[this.history.length - 1] : null;
	}

	get loadedRouterModels(): string[] {
		if (!serverStore.isRouterMode) return [];

		return modelsStore.models
			.filter((model) => modelsStore.isModelLoaded(model.model))
			.map((model) => model.model);
	}

	get totalSlotsCount(): number {
		if (this.slots.length > 0) return this.slots.length;

		return this.effectiveProps?.total_slots ?? 0;
	}

	get totalTokensResident(): number {
		return this.slots.reduce((acc, slot) => acc + getSlotTokensUsed(slot), 0);
	}

	clearHistory(): void {
		this.history = [];
		this.prevMetrics = null;
		this.prevPollTime = null;
	}

	pause(): void {
		this.isPolling = false;
		this.clearTimer();
	}

	async refresh(forceProps = false): Promise<void> {
		if (this.inFlight) return;

		this.inFlight = true;
		this.isRefreshing = true;

		try {
			const isRouter = serverStore.isRouterMode;
			const targetModel = this.resolveTargetModel(isRouter);
			const shouldFetchProps =
				forceProps || !this.activeProps || this.tickCount % PROPS_REFRESH_TICKS === 0;

			this.tickCount++;

			if (isRouter && !targetModel) {
				const healthRes = await DashboardService.fetchHealth();

				this.health = healthRes.status;
				this.healthMessage = healthRes.message;
				this.slots = [];
				this.slotsStatus = 'unknown';
				this.metrics = null;
				this.metricsStatus = 'unknown';
				this.activeProps = serverStore.props;
				this.lastUpdatedAt = Date.now();
				this.lastError = healthRes.status === 'error' ? healthRes.message : null;

				return;
			}

			const [healthRes, slotsRes, metricsRes, propsRes] = await Promise.all([
				DashboardService.fetchHealth(),
				DashboardService.fetchSlots(targetModel ?? undefined),
				DashboardService.fetchMetrics(targetModel ?? undefined),
				shouldFetchProps
					? DashboardService.fetchProps(targetModel ?? undefined)
					: Promise.resolve(this.activeProps)
			]);
			const now = Date.now();
			const props = propsRes ?? this.activeProps ?? serverStore.props;

			if (props) {
				this.activeProps = props;
			}

			if (props?.is_sleeping && healthRes.status === 'ok') {
				this.health = 'sleeping';
				this.healthMessage = 'Server is sleeping (idle)';
			} else {
				this.health = healthRes.status;
				this.healthMessage = healthRes.message;
			}

			this.slots = slotsRes.slots;
			this.slotsStatus = slotsRes.status;
			this.metrics = metricsRes.metrics;
			this.metricsStatus = metricsRes.status;
			this.lastUpdatedAt = now;
			this.lastError = healthRes.status === 'error' ? healthRes.message : null;

			const sample = this.computeSample(now, slotsRes.slots, metricsRes.metrics);

			this.history = [...this.history.slice(-(MAX_HISTORY_SAMPLES - 1)), sample];
			this.prevMetrics = metricsRes.metrics;
			this.prevPollTime = now;
		} finally {
			this.inFlight = false;
			this.isRefreshing = false;
		}
	}

	resume(): void {
		if (this.isPolling) return;

		this.isPolling = true;
		void this.pollTick();
	}

	selectModel(modelId: string | null): void {
		if (this.selectedModelId === modelId) return;

		this.selectedModelId = modelId;
		this.activeProps = null;
		this.slots = [];
		this.metrics = null;
		this.clearHistory();
		void this.refresh(true);
	}

	setPollInterval(intervalMs: number): void {
		this.pollIntervalMs = intervalMs;

		if (this.isPolling) {
			this.clearTimer();
			this.scheduleNext();
		}
	}

	start(): void {
		this.isPolling = true;
		void this.pollTick(true);
	}

	stop(): void {
		this.isPolling = false;
		this.clearTimer();
	}

	private clearTimer(): void {
		if (this.pollTimer !== null) {
			clearTimeout(this.pollTimer);
			this.pollTimer = null;
		}
	}

	private computeSample(
		now: number,
		slots: ApiSlotData[],
		metrics: DashboardMetricsSnapshot | null
	): DashboardSample {
		let genTps = 0;
		let promptTps = 0;

		if (metrics && this.prevMetrics && this.prevPollTime !== null && now > this.prevPollTime) {
			const dGenTokens = metrics.predictedTokensTotal - this.prevMetrics.predictedTokensTotal;
			const dGenSec = metrics.predictedSecondsTotal - this.prevMetrics.predictedSecondsTotal;
			const dPromptTokens = metrics.promptTokensTotal - this.prevMetrics.promptTokensTotal;
			const dPromptSec = metrics.promptSecondsTotal - this.prevMetrics.promptSecondsTotal;

			if (dGenTokens > 0 && dGenSec > 0) {
				genTps = dGenTokens / dGenSec;
			} else if (dGenTokens > 0) {
				genTps = dGenTokens / ((now - this.prevPollTime) / 1000);
			}

			if (dPromptTokens > 0 && dPromptSec > 0) {
				promptTps = dPromptTokens / dPromptSec;
			} else if (dPromptTokens > 0) {
				promptTps = dPromptTokens / ((now - this.prevPollTime) / 1000);
			}
		}

		if (genTps === 0) {
			for (const slot of slots) {
				if (
					slot.is_processing &&
					slot.state === 'generating' &&
					slot.timings?.predicted_per_second
				) {
					genTps += slot.timings.predicted_per_second;
				}
			}
		}

		if (promptTps === 0) {
			for (const slot of slots) {
				if (
					slot.is_processing &&
					slot.state === 'processing_prompt' &&
					slot.timings?.prompt_per_second
				) {
					promptTps += slot.timings.prompt_per_second;
				}
			}
		}

		const activeSlots =
			slots.length > 0
				? slots.filter((slot) => slot.is_processing).length
				: (metrics?.requestsProcessing ?? 0);

		return {
			activeSlots,
			deferredRequests: metrics?.requestsDeferred ?? 0,
			genTps,
			kvOccupancyPct: this.kvOccupancyPct,
			promptTps,
			timestamp: now
		};
	}

	private async pollTick(forceProps = false): Promise<void> {
		this.clearTimer();
		await this.refresh(forceProps);

		if (this.isPolling) {
			this.scheduleNext();
		}
	}

	private resolveTargetModel(isRouter: boolean): string | null {
		if (!isRouter) return null;

		const loaded = this.loadedRouterModels;

		if (loaded.length === 0) {
			this.selectedModelId = null;

			return null;
		}

		if (this.selectedModelId && loaded.includes(this.selectedModelId)) {
			return this.selectedModelId;
		}

		this.selectedModelId = loaded[0];

		return this.selectedModelId;
	}

	private scheduleNext(): void {
		this.clearTimer();
		this.pollTimer = setTimeout(() => {
			void this.pollTick(false);
		}, this.pollIntervalMs);
	}
}

export const dashboardStore = new DashboardStore();
