<script lang="ts">
	import { Activity, Clock, Cpu, Pause, Play, RefreshCw, Server, Trash2 } from '@lucide/svelte';
	import {
		DashboardMemoryPanel,
		DashboardMetricsPanel,
		DashboardSlotsPanel,
		DashboardSparkline
	} from '$lib/components/app/dashboard';
	import { Badge } from '$lib/components/ui/badge';
	import { Button } from '$lib/components/ui/button';
	import { APP_NAME, ROUTES } from '$lib/constants';
	import { dashboardStore, modelsStore, serverStore } from '$lib/stores';
	import { onMount } from 'svelte';

	const INTERVAL_OPTIONS = [
		{ label: '0.5s', ms: 500 },
		{ label: '1s', ms: 1000 },
		{ label: '2s', ms: 2000 },
		{ label: '5s', ms: 5000 }
	];

	let nowSec = $state(Math.floor(Date.now() / 1000));

	onMount(() => {
		if (modelsStore.models.length === 0) {
			void modelsStore.fetch().catch(() => {});
		} else if (serverStore.isRouterMode) {
			void modelsStore.fetchRouterModels().catch(() => {});
		}

		dashboardStore.start();

		const clock = setInterval(() => {
			nowSec = Math.floor(Date.now() / 1000);
		}, 1000);

		return () => {
			clearInterval(clock);
			dashboardStore.stop();
		};
	});

	function formatParams(n: number | undefined): string {
		if (!n || n <= 0) return '-';

		if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;

		if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;

		return n.toLocaleString();
	}

	function formatBytes(bytes: number | undefined): string {
		if (!bytes || bytes <= 0) return '-';

		const gib = 1024 * 1024 * 1024;
		const mib = 1024 * 1024;

		if (bytes >= gib) return `${(bytes / gib).toFixed(2)} GiB`;

		return `${(bytes / mib).toFixed(0)} MiB`;
	}

	function formatUptime(startUnix: number | null | undefined, currentSec: number): string {
		if (!startUnix || startUnix <= 0) return '-';

		const diff = Math.max(0, currentSec - Math.floor(startUnix));
		const d = Math.floor(diff / 86400);
		const h = Math.floor((diff % 86400) / 3600);
		const m = Math.floor((diff % 3600) / 60);
		const s = diff % 60;

		if (d > 0) return `${d}d ${h}h ${m}m`;

		if (h > 0) return `${h}h ${m}m ${s}s`;

		if (m > 0) return `${m}m ${s}s`;

		return `${s}s`;
	}

	let propsData = $derived(dashboardStore.effectiveProps);
	let genSeries = $derived(dashboardStore.history.map((s) => s.genTps));
	let promptSeries = $derived(dashboardStore.history.map((s) => s.promptTps));
	let activeSlotsSeries = $derived(dashboardStore.history.map((s) => s.activeSlots));
	let kvSeries = $derived(dashboardStore.history.map((s) => s.kvOccupancyPct));
	let activeModelLabel = $derived(
		dashboardStore.selectedModelId ??
			propsData?.model_alias ??
			modelsStore.singleModelName ??
			'No model loaded'
	);
	let healthBadge = $derived.by(() => {
		switch (dashboardStore.health) {
			case 'ok':
				return {
					dot: 'bg-emerald-500',
					label: 'Healthy',
					pill: 'border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
				};
			case 'loading':
				return {
					dot: 'bg-amber-500 animate-pulse',
					label: 'Loading',
					pill: 'border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300'
				};
			case 'sleeping':
				return {
					dot: 'bg-sky-500',
					label: 'Sleeping',
					pill: 'border-sky-500/30 bg-sky-500/15 text-sky-700 dark:text-sky-300'
				};
			case 'error':
				return {
					dot: 'bg-destructive',
					label: 'Unreachable',
					pill: 'border-destructive/30 bg-destructive/15 text-destructive'
				};
			default:
				return {
					dot: 'bg-muted-foreground',
					label: 'Connecting',
					pill: 'border-border bg-muted text-muted-foreground'
				};
		}
	});
	let activeModelMeta = $derived(
		[
			propsData?.model_ftype,
			propsData?.model_n_params ? formatParams(propsData.model_n_params) : null,
			propsData?.model_size ? formatBytes(propsData.model_size) : null
		]
			.filter(Boolean)
			.join(' | ')
	);
	let slotContextMeta = $derived(
		[
			propsData?.default_generation_settings?.n_ctx
				? `${propsData.default_generation_settings.n_ctx.toLocaleString()} tok/slot`
				: null,
			propsData?.n_batch ? `batch ${propsData.n_batch}/${propsData.n_ubatch ?? '-'}` : null
		]
			.filter(Boolean)
			.join(' | ') || '-'
	);
	let lastUpdatedLabel = $derived(
		dashboardStore.lastUpdatedAt ? new Date(dashboardStore.lastUpdatedAt).toLocaleTimeString() : '-'
	);
	let buildMeta = $derived(
		[`updated ${lastUpdatedLabel}`, propsData?.build_info ?? null].filter(Boolean).join(' | ')
	);
</script>

<svelte:head>
	<title>Dashboard - {APP_NAME}</title>
</svelte:head>

<div
	class="mx-auto flex min-h-dvh w-full max-w-7xl flex-col gap-5 px-4 pt-(--page-top) pb-10 md:px-8 md:pt-6"
>
	<div class="flex flex-wrap items-start justify-between gap-4">
		<div class="flex min-w-0 flex-col gap-1">
			<div class="flex flex-wrap items-center gap-2.5">
				<h1 class="text-2xl font-semibold tracking-tight">Server Dashboard</h1>

				<span
					class={[
						'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium',
						healthBadge.pill
					]}
				>
					<span class={['h-2 w-2 rounded-full', healthBadge.dot]}></span>
					{healthBadge.label}
				</span>

				<Badge class="text-xs uppercase" variant="outline">
					{serverStore.isRouterMode ? 'Router' : 'Model'}
				</Badge>
			</div>

			<p class="truncate text-sm text-muted-foreground">
				Live slots, throughput, KV cache occupancy, memory breakdown and runtime telemetry.
			</p>
		</div>

		<div class="flex flex-wrap items-center gap-2">
			<div class="inline-flex items-center rounded-lg border border-border/70 bg-muted/40 p-0.5">
				{#each INTERVAL_OPTIONS as opt (opt.ms)}
					<button
						class={[
							'rounded-md px-2 py-1 text-xs font-medium transition-colors tabular-nums',
							dashboardStore.pollIntervalMs === opt.ms
								? 'bg-background text-foreground shadow-xs'
								: 'text-muted-foreground hover:text-foreground'
						]}
						onclick={() => dashboardStore.setPollInterval(opt.ms)}
						type="button"
					>
						{opt.label}
					</button>
				{/each}
			</div>

			<Button
				onclick={() =>
					dashboardStore.isPolling ? dashboardStore.pause() : dashboardStore.resume()}
				size="sm"
				variant="outline"
			>
				{#if dashboardStore.isPolling}
					<Pause class="mr-1.5 h-3.5 w-3.5" />
					Pause
				{:else}
					<Play class="mr-1.5 h-3.5 w-3.5" />
					Resume
				{/if}
			</Button>

			<Button
				disabled={dashboardStore.isRefreshing}
				onclick={() => dashboardStore.refresh(true)}
				size="sm"
				variant="outline"
			>
				<RefreshCw class={['mr-1.5 h-3.5 w-3.5', dashboardStore.isRefreshing && 'animate-spin']} />
				Refresh
			</Button>

			<Button
				onclick={() => dashboardStore.clearHistory()}
				size="sm"
				title="Clear chart history"
				variant="ghost"
			>
				<Trash2 class="h-3.5 w-3.5" />
			</Button>
		</div>
	</div>

	{#if dashboardStore.lastError}
		<div
			class="rounded-xl border border-destructive/40 bg-destructive/10 px-4 py-3 text-xs text-destructive"
		>
			{dashboardStore.lastError}
		</div>
	{/if}

	{#if serverStore.isRouterMode}
		<div
			class="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border/70 bg-card px-4 py-3"
		>
			<div class="flex flex-wrap items-center gap-2 text-xs">
				<span class="font-medium text-muted-foreground">Loaded model instances:</span>

				{#if dashboardStore.loadedRouterModels.length === 0}
					<span class="text-muted-foreground">None loaded.</span>

					<a class="font-medium text-primary underline underline-offset-2" href={ROUTES.MODELS}>
						Open Models Manager
					</a>
				{:else}
					{#each dashboardStore.loadedRouterModels as modelId (modelId)}
						<button
							class={[
								'rounded-md border px-2.5 py-1 text-xs font-medium transition-colors',
								dashboardStore.selectedModelId === modelId
									? 'border-primary bg-primary/10 text-primary'
									: 'border-border bg-background text-muted-foreground hover:text-foreground'
							]}
							onclick={() => dashboardStore.selectModel(modelId)}
							type="button"
						>
							{modelId}
						</button>
					{/each}
				{/if}
			</div>

			<span class="text-xs text-muted-foreground tabular-nums">
				{modelsStore.models.length} registered
			</span>
		</div>
	{/if}

	<div
		class="grid grid-cols-1 gap-3 rounded-xl border border-border/70 bg-card p-4 sm:grid-cols-2 lg:grid-cols-4"
	>
		<div class="flex flex-col gap-1">
			<span class="flex items-center gap-1.5 text-xs text-muted-foreground">
				<Server class="h-3.5 w-3.5" />
				Active Model
			</span>

			<span class="truncate text-sm font-semibold" title={activeModelLabel}>
				{activeModelLabel}
			</span>

			<span class="text-xs text-muted-foreground tabular-nums">
				{activeModelMeta || '-'}
			</span>
		</div>

		<div class="flex flex-col gap-1">
			<span class="flex items-center gap-1.5 text-xs text-muted-foreground">
				<Activity class="h-3.5 w-3.5" />
				Slots & Context
			</span>

			<span class="text-sm font-semibold tabular-nums">
				{dashboardStore.activeSlotsCount} / {dashboardStore.totalSlotsCount} active
			</span>

			<span class="text-xs text-muted-foreground tabular-nums">
				{slotContextMeta}
			</span>
		</div>

		<div class="flex flex-col gap-1">
			<span class="flex items-center gap-1.5 text-xs text-muted-foreground">
				<Cpu class="h-3.5 w-3.5" />
				Resident KV Tokens
			</span>

			<span class="text-sm font-semibold tabular-nums">
				{dashboardStore.totalTokensResident.toLocaleString()} tok
			</span>

			<span class="text-xs text-muted-foreground tabular-nums">
				{dashboardStore.kvOccupancyPct.toFixed(1)}% of slot context
			</span>
		</div>

		<div class="flex flex-col gap-1">
			<span class="flex items-center gap-1.5 text-xs text-muted-foreground">
				<Clock class="h-3.5 w-3.5" />
				Uptime & Build
			</span>

			<span class="text-sm font-semibold tabular-nums">
				{formatUptime(dashboardStore.metrics?.processStartUnix, nowSec)}
			</span>

			<span
				class="truncate text-xs text-muted-foreground tabular-nums"
				title={propsData?.build_info ?? ''}
			>
				{buildMeta}
			</span>
		</div>
	</div>

	<div class="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
		<DashboardSparkline
			accentClass="text-emerald-600 dark:text-emerald-400"
			subtitle="Live token generation rate"
			title="Decode Throughput"
			unit="t/s"
			values={genSeries}
		/>

		<DashboardSparkline
			accentClass="text-sky-600 dark:text-sky-400"
			subtitle="Live prompt ingestion rate"
			title="Prompt Throughput"
			unit="t/s"
			values={promptSeries}
		/>

		<DashboardSparkline
			accentClass="text-amber-600 dark:text-amber-400"
			formatValue={(v) => Math.round(v).toString()}
			maxValue={Math.max(1, dashboardStore.totalSlotsCount)}
			subtitle={`${dashboardStore.metrics?.requestsDeferred ?? 0} deferred in queue`}
			title="Active Slots"
			unit={`/ ${dashboardStore.totalSlotsCount}`}
			values={activeSlotsSeries}
		/>

		<DashboardSparkline
			accentClass="text-violet-600 dark:text-violet-400"
			maxValue={100}
			subtitle={`${dashboardStore.totalTokensResident.toLocaleString()} tokens in KV`}
			title="KV Cache Occupancy"
			unit="%"
			values={kvSeries}
		/>
	</div>

	<DashboardSlotsPanel slots={dashboardStore.slots} slotsStatus={dashboardStore.slotsStatus} />

	<DashboardMemoryPanel memory={propsData?.memory} />

	<DashboardMetricsPanel
		metrics={dashboardStore.metrics}
		metricsStatus={dashboardStore.metricsStatus}
	/>
</div>
