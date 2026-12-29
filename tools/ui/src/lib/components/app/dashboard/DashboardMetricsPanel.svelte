<script lang="ts">
	import {
		AlertTriangle,
		ChevronDown,
		ChevronRight,
		Database,
		Gauge,
		Search,
		Sparkles
	} from '@lucide/svelte';
	import { Badge } from '$lib/components/ui/badge';
	import { Input } from '$lib/components/ui/input';
	import type { DashboardEndpointSupport, DashboardMetricsSnapshot } from '$lib/types/dashboard';

	interface Props {
		metrics: DashboardMetricsSnapshot | null;
		metricsStatus: DashboardEndpointSupport;
	}

	let { metrics, metricsStatus }: Props = $props();

	let showRawMetrics = $state(false);
	let rawFilter = $state('');

	function formatBytes(bytes: number): string {
		if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';

		const gib = 1024 * 1024 * 1024;
		const mib = 1024 * 1024;

		if (bytes >= gib) return `${(bytes / gib).toFixed(2)} GiB`;

		if (bytes >= mib) return `${(bytes / mib).toFixed(1)} MiB`;

		return `${(bytes / 1024).toFixed(1)} KiB`;
	}

	function formatDuration(seconds: number): string {
		if (!Number.isFinite(seconds) || seconds <= 0) return '0.0s';

		if (seconds >= 3600) {
			const h = Math.floor(seconds / 3600);
			const m = Math.floor((seconds % 3600) / 60);

			return `${h}h ${m}m`;
		}

		if (seconds >= 60) {
			const m = Math.floor(seconds / 60);
			const s = Math.floor(seconds % 60);

			return `${m}m ${s}s`;
		}

		return `${seconds.toFixed(1)}s`;
	}

	function formatCompact(value: number): string {
		if (!Number.isFinite(value)) return '0';

		if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(2)}M`;

		if (value >= 10_000) return `${(value / 1_000).toFixed(1)}k`;

		return Math.round(value).toLocaleString();
	}

	let promptCacheHitRate = $derived.by(() => {
		if (!metrics) return null;

		const total = metrics.promptTokensTotal + metrics.promptTokensCachedTotal;

		if (total <= 0) return null;

		return (metrics.promptTokensCachedTotal / total) * 100;
	});

	let avgPromptTps = $derived(
		metrics && metrics.promptSecondsTotal > 0
			? metrics.promptTokensTotal / metrics.promptSecondsTotal
			: 0
	);

	let avgGenTps = $derived(
		metrics && metrics.predictedSecondsTotal > 0
			? metrics.predictedTokensTotal / metrics.predictedSecondsTotal
			: 0
	);

	let specAcceptRate = $derived(
		metrics && metrics.specDraftTokensTotal > 0
			? (metrics.specAcceptedTokensTotal / metrics.specDraftTokensTotal) * 100
			: null
	);

	let specMeanAcceptLen = $derived(
		metrics && metrics.specDraftsTotal > 0
			? 1 + metrics.specAcceptedTokensTotal / metrics.specDraftsTotal
			: null
	);

	let hasDiskCacheActivity = $derived(
		Boolean(
			metrics &&
			(metrics.diskCacheFiles > 0 ||
				metrics.diskCacheBytes > 0 ||
				metrics.diskCacheSaves > 0 ||
				metrics.diskCacheLoads > 0)
		)
	);

	let hasRamCacheActivity = $derived(
		Boolean(
			metrics &&
			(metrics.ramCacheEntries > 0 || metrics.ramCacheBytes > 0 || metrics.ramCacheLimitBytes > 0)
		)
	);

	let filteredRawSeries = $derived.by(() => {
		if (!metrics) return [];

		const q = rawFilter.trim().toLowerCase();

		if (!q) return metrics.rawSeries;

		return metrics.rawSeries.filter(
			(s) =>
				s.name.toLowerCase().includes(q) ||
				s.help.toLowerCase().includes(q) ||
				Object.values(s.labels).some((v) => v.toLowerCase().includes(q))
		);
	});
</script>

<div class="flex flex-col gap-4">
	{#if metricsStatus === 'disabled'}
		<div
			class="flex flex-col gap-1.5 rounded-xl border border-dashed border-border bg-card/60 p-4 text-xs text-muted-foreground"
		>
			<div class="flex items-center gap-2 font-medium text-foreground">
				<Gauge class="h-4 w-4 text-muted-foreground" />
				Prometheus Metrics Disabled
			</div>

			<p>
				Start <code>llama-server</code> with <code>--metrics</code> to unlock cumulative token counters,
				prompt cache hit rates, RAM/disk cache utilization, speculative acceptance curves, KV preemption
				counts, and exact delta throughput graphs.
			</p>
		</div>
	{:else if metrics}
		<div class="grid grid-cols-1 gap-4 lg:grid-cols-2">
			<div class="flex flex-col gap-3 rounded-xl border border-border/70 bg-card p-4">
				<div class="flex items-center justify-between gap-2">
					<div class="flex items-center gap-2">
						<Gauge class="h-4 w-4 text-muted-foreground" />

						<h2 class="text-sm font-semibold">Cumulative Workload & Efficiency</h2>
					</div>

					{#if promptCacheHitRate !== null}
						<Badge class="text-xs tabular-nums" variant="secondary">
							KV cache hit {promptCacheHitRate.toFixed(1)}%
						</Badge>
					{/if}
				</div>

				<div class="grid grid-cols-2 gap-3 sm:grid-cols-3">
					<div class="rounded-lg bg-muted/40 p-2.5 tabular-nums">
						<div class="text-[11px] text-muted-foreground">Prompt Processed</div>

						<div class="text-base font-semibold">{formatCompact(metrics.promptTokensTotal)}</div>

						<div class="text-[11px] text-muted-foreground">
							{avgPromptTps > 0
								? `${avgPromptTps.toFixed(1)} t/s avg`
								: formatDuration(metrics.promptSecondsTotal)}
						</div>
					</div>

					<div class="rounded-lg bg-muted/40 p-2.5 tabular-nums">
						<div class="text-[11px] text-muted-foreground">Prompt Cached</div>

						<div class="text-base font-semibold text-violet-600 dark:text-violet-400">
							{formatCompact(metrics.promptTokensCachedTotal)}
						</div>

						<div class="text-[11px] text-muted-foreground">reused tokens</div>
					</div>

					<div class="rounded-lg bg-muted/40 p-2.5 tabular-nums">
						<div class="text-[11px] text-muted-foreground">Tokens Generated</div>

						<div class="text-base font-semibold text-emerald-600 dark:text-emerald-400">
							{formatCompact(metrics.predictedTokensTotal)}
						</div>

						<div class="text-[11px] text-muted-foreground">
							{avgGenTps > 0
								? `${avgGenTps.toFixed(1)} t/s avg`
								: formatDuration(metrics.predictedSecondsTotal)}
						</div>
					</div>

					<div class="rounded-lg bg-muted/40 p-2.5 tabular-nums">
						<div class="text-[11px] text-muted-foreground">Decode Steps</div>

						<div class="text-base font-semibold">{formatCompact(metrics.nDecodeTotal)}</div>

						<div class="text-[11px] text-muted-foreground">
							{metrics.avgBusySlotsPerDecode.toFixed(2)} slots/step
						</div>
					</div>

					<div class="rounded-lg bg-muted/40 p-2.5 tabular-nums">
						<div class="text-[11px] text-muted-foreground">Peak Sequence</div>

						<div class="text-base font-semibold">{formatCompact(metrics.nTokensMax)}</div>

						<div class="text-[11px] text-muted-foreground">max prompt + gen</div>
					</div>

					<div class="rounded-lg bg-muted/40 p-2.5 tabular-nums">
						<div class="text-[11px] text-muted-foreground">Deferred Queue</div>

						<div
							class={[
								'text-base font-semibold',
								metrics.requestsDeferred > 0 ? 'text-amber-600 dark:text-amber-400' : ''
							]}
						>
							{metrics.requestsDeferred}
						</div>

						<div class="text-[11px] text-muted-foreground">
							{metrics.requestsProcessing} processing
						</div>
					</div>
				</div>

				{#if metrics.kvPreemptionsTotal > 0}
					<div
						class="flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-700 dark:text-amber-300 tabular-nums"
					>
						<AlertTriangle class="h-4 w-4 shrink-0" />

						<span>
							KV cache pressure: <strong>{metrics.kvPreemptionsTotal}</strong> preemption(s),
							<strong>{metrics.kvPreemptedTokensTotal.toLocaleString()}</strong> tokens evicted for recompute.
						</span>
					</div>
				{/if}
			</div>

			<div class="flex flex-col gap-3 rounded-xl border border-border/70 bg-card p-4">
				<div class="flex items-center justify-between gap-2">
					<div class="flex items-center gap-2">
						<Database class="h-4 w-4 text-muted-foreground" />

						<h2 class="text-sm font-semibold">Prompt Cache (RAM & Disk)</h2>
					</div>

					{#if hasRamCacheActivity}
						<Badge class="text-xs tabular-nums" variant="outline">
							{metrics.ramCacheEntries} in RAM
						</Badge>
					{/if}
				</div>

				{#if hasRamCacheActivity}
					{@const ramPct =
						metrics.ramCacheLimitBytes > 0
							? Math.min(100, (metrics.ramCacheBytes / metrics.ramCacheLimitBytes) * 100)
							: 0}

					<div class="flex flex-col gap-1.5 rounded-lg bg-muted/40 p-3">
						<div class="flex items-center justify-between text-xs tabular-nums">
							<span class="font-medium">RAM Prompt Cache</span>

							<span class="text-muted-foreground">
								{formatBytes(metrics.ramCacheBytes)}
								{#if metrics.ramCacheLimitBytes > 0}
									/ {formatBytes(metrics.ramCacheLimitBytes)} ({ramPct.toFixed(1)}%)
								{/if}
							</span>
						</div>

						{#if metrics.ramCacheLimitBytes > 0}
							<div class="h-2 w-full overflow-hidden rounded-full bg-muted">
								<div style:width={`${ramPct}%`} class="h-full bg-violet-500"></div>
							</div>
						{/if}

						<div
							class="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-muted-foreground tabular-nums"
						>
							<span>{metrics.ramCacheEntries} cached states</span>

							<span>{metrics.ramCacheTokens.toLocaleString()} tokens</span>
						</div>
					</div>
				{/if}

				{#if hasDiskCacheActivity}
					<div class="flex flex-col gap-1.5 rounded-lg bg-muted/40 p-3">
						<div class="flex items-center justify-between text-xs tabular-nums">
							<span class="font-medium">Disk Prompt Cache</span>

							<span class="text-muted-foreground">
								{metrics.diskCacheFiles} files ({formatBytes(metrics.diskCacheBytes)})
							</span>
						</div>

						<div
							class="grid grid-cols-2 gap-2 text-[11px] text-muted-foreground tabular-nums sm:grid-cols-3"
						>
							<span>
								Loads: <strong class="text-foreground">{metrics.diskCacheLoads}</strong>
								({formatBytes(metrics.diskCacheLoadBytes)})
							</span>

							<span>
								Saves: <strong class="text-foreground">{metrics.diskCacheSaves}</strong>
								({formatBytes(metrics.diskCacheSaveBytes)})
							</span>

							<span>
								Evictions: <strong class="text-foreground">{metrics.diskCacheEvictions}</strong>
							</span>
						</div>

						{#if Object.values(metrics.diskCacheSkips).some((v) => v > 0)}
							<div class="flex flex-wrap gap-2 text-[11px] text-muted-foreground tabular-nums">
								<span>Skips:</span>

								{#each Object.entries(metrics.diskCacheSkips) as [reason, count] (reason)}
									{#if count > 0}
										<Badge class="px-1.5 py-0 text-[10px]" variant="outline">
											{reason}: {count}
										</Badge>
									{/if}
								{/each}
							</div>
						{/if}
					</div>
				{:else if !hasRamCacheActivity}
					<p class="text-xs text-muted-foreground">
						No RAM or disk prompt cache entries recorded yet.
					</p>
				{/if}

				{#if metrics.specDraftTokensTotal > 0}
					<div class="flex flex-col gap-2 rounded-lg border border-border/60 bg-muted/30 p-3">
						<div class="flex flex-wrap items-center justify-between gap-2">
							<div class="flex items-center gap-1.5 text-xs font-medium">
								<Sparkles class="h-3.5 w-3.5 text-amber-500" />
								Speculative Decoding
							</div>

							<div class="flex items-center gap-2 text-xs tabular-nums">
								{#if specAcceptRate !== null}
									<Badge variant="secondary">accept {specAcceptRate.toFixed(1)}%</Badge>
								{/if}

								{#if specMeanAcceptLen !== null}
									<Badge variant="outline">mean len {specMeanAcceptLen.toFixed(2)}</Badge>
								{/if}
							</div>
						</div>

						<div
							class="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-muted-foreground tabular-nums"
						>
							<span>Drafted: {metrics.specDraftTokensTotal.toLocaleString()}</span>

							<span>Accepted: {metrics.specAcceptedTokensTotal.toLocaleString()}</span>

							<span>Steps: {metrics.specDraftsTotal.toLocaleString()}</span>
						</div>

						{#if metrics.specAcceptedPerPos.length > 0 && metrics.specDraftsTotal > 0}
							<div class="flex flex-col gap-1 pt-1">
								<div class="text-[10px] uppercase tracking-wide text-muted-foreground">
									Acceptance by Draft Position
								</div>

								<div class="flex items-end gap-1.5 pt-1">
									{#each metrics.specAcceptedPerPos as item (item.position)}
										{@const rate = Math.min(100, (item.accepted / metrics.specDraftsTotal) * 100)}

										<div class="flex flex-1 flex-col items-center gap-1">
											<div class="flex h-12 w-full items-end overflow-hidden rounded-sm bg-muted">
												<div
													style:height={`${rate}%`}
													class="w-full bg-amber-500/80"
													title={`pos ${item.position}: ${rate.toFixed(1)}% (${item.accepted})`}
												></div>
											</div>

											<span class="text-[10px] text-muted-foreground tabular-nums">
												#{item.position}
											</span>
										</div>
									{/each}
								</div>
							</div>
						{/if}
					</div>
				{/if}
			</div>
		</div>

		<div class="rounded-xl border border-border/70 bg-card">
			<button
				class="flex w-full items-center justify-between px-4 py-3 text-left text-xs font-medium hover:bg-muted/40"
				onclick={() => (showRawMetrics = !showRawMetrics)}
				type="button"
			>
				<span class="flex items-center gap-2">
					{#if showRawMetrics}
						<ChevronDown class="h-4 w-4 text-muted-foreground" />
					{:else}
						<ChevronRight class="h-4 w-4 text-muted-foreground" />
					{/if}
					Raw Prometheus Series ({metrics.rawSeries.length})
				</span>

				<span class="text-muted-foreground">
					{showRawMetrics ? 'Hide' : 'Inspect'}
				</span>
			</button>

			{#if showRawMetrics}
				<div class="flex flex-col gap-3 border-t border-border/70 p-4">
					<div class="relative max-w-sm">
						<Search
							class="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground"
						/>

						<Input
							bind:value={rawFilter}
							class="h-8 pl-8 text-xs"
							placeholder="Filter metric name or description..."
						/>
					</div>

					<div class="max-h-72 overflow-auto rounded-lg border border-border/60">
						<table class="w-full text-left text-xs">
							<thead
								class="sticky top-0 bg-muted/80 text-[11px] text-muted-foreground backdrop-blur"
							>
								<tr>
									<th class="px-3 py-2 font-medium">Metric</th>

									<th class="px-3 py-2 font-medium">Type</th>

									<th class="px-3 py-2 text-right font-medium">Value</th>
								</tr>
							</thead>

							<tbody class="divide-y divide-border/50">
								{#each filteredRawSeries as item (`${item.rawName}:${JSON.stringify(item.labels)}`)}
									<tr class="hover:bg-muted/30">
										<td class="px-3 py-1.5">
											<div class="font-mono text-[11px] text-foreground">
												{item.name}
												{#if Object.keys(item.labels).length > 0}
													<span class="text-muted-foreground">
														{`{${Object.entries(item.labels)
															.map(([k, v]) => `${k}="${v}"`)
															.join(', ')}}`}
													</span>
												{/if}
											</div>

											{#if item.help}
												<div class="text-[10px] text-muted-foreground">{item.help}</div>
											{/if}
										</td>

										<td class="px-3 py-1.5">
											<Badge class="px-1.5 py-0 text-[10px]" variant="outline">
												{item.type}
											</Badge>
										</td>

										<td class="px-3 py-1.5 text-right font-mono text-[11px] tabular-nums">
											{Number.isInteger(item.value)
												? item.value.toLocaleString()
												: item.value.toFixed(4)}
										</td>
									</tr>
								{/each}
							</tbody>
						</table>
					</div>
				</div>
			{/if}
		</div>
	{/if}
</div>
