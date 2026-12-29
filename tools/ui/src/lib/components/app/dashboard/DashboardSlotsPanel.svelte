<script lang="ts">
	import { Layers, Sparkles, Zap } from '@lucide/svelte';
	import { Badge } from '$lib/components/ui/badge';
	import { getSlotNextToken, getSlotTokensUsed } from '$lib/stores/dashboard.svelte';
	import type { ApiSlotData } from '$lib/types/api';
	import type { DashboardEndpointSupport } from '$lib/types/dashboard';

	interface Props {
		slots: ApiSlotData[];
		slotsStatus: DashboardEndpointSupport;
	}

	let { slots, slotsStatus }: Props = $props();

	function getSlotStateLabel(slot: ApiSlotData): string {
		if (slot.state) {
			switch (slot.state) {
				case 'generating':
					return 'Generating';
				case 'processing_prompt':
					return 'Prompt Prefill';
				case 'done_prompt':
					return 'Prompt Done';
				case 'started':
					return 'Starting';
				case 'wait_other':
					return 'Waiting Donor';
				case 'preempted':
					return 'Preempted';
				case 'idle':
					return (slot.n_tokens_cached ?? slot.n_prompt_tokens ?? 0) > 0
						? 'Idle (Warm KV)'
						: 'Idle';
			}
		}

		return slot.is_processing ? 'Processing' : 'Idle';
	}

	function getSlotBadgeClass(slot: ApiSlotData): string {
		const state = slot.state ?? (slot.is_processing ? 'generating' : 'idle');

		if (state === 'generating') {
			return 'border-emerald-500/30 bg-emerald-500/15 text-emerald-600 dark:text-emerald-400';
		}

		if (state === 'processing_prompt' || state === 'started' || state === 'done_prompt') {
			return 'border-sky-500/30 bg-sky-500/15 text-sky-600 dark:text-sky-400';
		}

		if (state === 'wait_other' || state === 'preempted') {
			return 'border-amber-500/30 bg-amber-500/15 text-amber-600 dark:text-amber-400';
		}

		return 'border-border bg-muted/60 text-muted-foreground';
	}

	function getDotClass(slot: ApiSlotData): string {
		const state = slot.state ?? (slot.is_processing ? 'generating' : 'idle');

		if (state === 'generating') return 'bg-emerald-500 animate-pulse';

		if (state === 'processing_prompt' || state === 'started' || state === 'done_prompt') {
			return 'bg-sky-500 animate-pulse';
		}

		if (state === 'wait_other' || state === 'preempted') return 'bg-amber-500';

		return (slot.n_tokens_cached ?? slot.n_prompt_tokens ?? 0) > 0
			? 'bg-muted-foreground/60'
			: 'bg-muted-foreground/30';
	}

	function pct(value: number, total: number): number {
		if (total <= 0 || value <= 0) return 0;

		return Math.min(100, (value / total) * 100);
	}

	let activeCount = $derived(slots.filter((s) => s.is_processing).length);
	let warmIdleCount = $derived(
		slots.filter((s) => !s.is_processing && (s.n_tokens_cached ?? s.n_prompt_tokens ?? 0) > 0)
			.length
	);
</script>

<div class="flex flex-col gap-3 rounded-xl border border-border/70 bg-card p-4">
	<div class="flex flex-wrap items-center justify-between gap-2">
		<div class="flex items-center gap-2">
			<Layers class="h-4 w-4 text-muted-foreground" />

			<h2 class="text-sm font-semibold">Inference Slots</h2>
		</div>

		<div class="flex flex-wrap items-center gap-1.5 text-xs tabular-nums">
			<Badge variant="secondary">{activeCount} active</Badge>

			{#if warmIdleCount > 0}
				<Badge variant="outline">{warmIdleCount} warm KV</Badge>
			{/if}

			<Badge variant="outline">{slots.length} total</Badge>
		</div>
	</div>

	{#if slotsStatus === 'disabled'}
		<div class="rounded-lg border border-dashed border-border p-4 text-xs text-muted-foreground">
			The <code>/slots</code> endpoint is disabled on this server. Restart <code>llama-server</code>
			with <code>--slots</code> enabled to inspect live per-slot state.
		</div>
	{:else if slots.length === 0}
		<div class="rounded-lg border border-dashed border-border p-4 text-xs text-muted-foreground">
			No slot telemetry available yet.
		</div>
	{:else}
		<div class="grid grid-cols-1 gap-3 lg:grid-cols-2">
			{#each slots as slot (slot.id)}
				{@const next = getSlotNextToken(slot)}
				{@const totalUsed = getSlotTokensUsed(slot)}
				{@const cachedTok = slot.n_prompt_tokens_cache ?? 0}
				{@const processedTok = slot.n_prompt_tokens_processed ?? 0}
				{@const decodedTok = next?.n_decoded ?? 0}
				{@const residentTok = slot.n_tokens_cached ?? slot.n_prompt_tokens ?? 0}
				{@const ctxFillPct = pct(totalUsed, slot.n_ctx)}
				{@const promptTotal = slot.n_prompt_tokens ?? 0}
				{@const promptDone = cachedTok + processedTok}
				{@const draftN = slot.timings?.draft_n ?? 0}
				{@const draftAcc = slot.timings?.draft_n_accepted ?? 0}

				<div
					class={[
						'flex flex-col gap-2.5 rounded-lg border p-3 transition-colors',
						slot.is_processing
							? 'border-primary/40 bg-primary/[0.02]'
							: 'border-border/70 bg-background/50'
					]}
				>
					<div class="flex flex-wrap items-center justify-between gap-2">
						<div class="flex items-center gap-2">
							<span class={['h-2 w-2 rounded-full', getDotClass(slot)]}></span>

							<span class="text-sm font-semibold tabular-nums">Slot #{slot.id}</span>

							<span
								class={[
									'inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium',
									getSlotBadgeClass(slot)
								]}
							>
								{getSlotStateLabel(slot)}
							</span>
						</div>

						<div
							class="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground tabular-nums"
						>
							{#if slot.id_task !== undefined && slot.id_task >= 0}
								<span>task #{slot.id_task}</span>
							{/if}

							{#if slot.speculative}
								<Badge class="gap-1 px-1.5 py-0 text-[10px]" variant="secondary">
									<Sparkles class="h-2.5 w-2.5" />
									spec
								</Badge>
							{/if}

							{#if slot.shares_cells}
								<Badge class="px-1.5 py-0 text-[10px]" variant="outline">shared KV</Badge>
							{/if}

							{#if slot.id_slot_donor !== undefined && slot.id_slot_donor >= 0}
								<Badge class="px-1.5 py-0 text-[10px]" variant="outline">
									donor #{slot.id_slot_donor}
								</Badge>
							{/if}
						</div>
					</div>

					<div class="flex flex-col gap-1">
						<div
							class="flex items-center justify-between text-[11px] text-muted-foreground tabular-nums"
						>
							<span>
								Context: <strong class="text-foreground">{totalUsed.toLocaleString()}</strong> /
								{slot.n_ctx.toLocaleString()} tok
							</span>

							<span>{ctxFillPct.toFixed(1)}%</span>
						</div>

						<div class="flex h-2 w-full overflow-hidden rounded-full bg-muted">
							{#if slot.is_processing}
								{#if cachedTok > 0}
									<div
										style:width={`${pct(cachedTok, slot.n_ctx)}%`}
										class="h-full bg-violet-500"
										title={`Prompt cache reuse: ${cachedTok.toLocaleString()} tok`}
									></div>
								{/if}

								{#if processedTok > 0}
									<div
										style:width={`${pct(processedTok, slot.n_ctx)}%`}
										class="h-full bg-sky-500"
										title={`Prompt processed: ${processedTok.toLocaleString()} tok`}
									></div>
								{/if}

								{#if decodedTok > 0}
									<div
										style:width={`${pct(decodedTok, slot.n_ctx)}%`}
										class="h-full bg-emerald-500"
										title={`Generated: ${decodedTok.toLocaleString()} tok`}
									></div>
								{/if}
							{:else if residentTok > 0}
								<div
									style:width={`${pct(residentTok, slot.n_ctx)}%`}
									class="h-full bg-muted-foreground/45"
									title={`Warm KV prefix resident: ${residentTok.toLocaleString()} tok`}
								></div>
							{/if}
						</div>
					</div>

					{#if slot.state === 'processing_prompt' && promptTotal > 0}
						<div class="flex flex-col gap-1">
							<div
								class="flex items-center justify-between text-[11px] text-sky-600 dark:text-sky-400 tabular-nums"
							>
								<span>Prefill progress</span>

								<span>
									{Math.min(promptDone, promptTotal).toLocaleString()} / {promptTotal.toLocaleString()}
									tok ({pct(promptDone, promptTotal).toFixed(0)}%)
								</span>
							</div>

							<div class="h-1.5 w-full overflow-hidden rounded-full bg-sky-500/15">
								<div
									style:width={`${pct(promptDone, promptTotal)}%`}
									class="h-full bg-sky-500 transition-all duration-300"
								></div>
							</div>
						</div>
					{/if}

					<div
						class="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] text-muted-foreground tabular-nums sm:grid-cols-4"
					>
						<div>
							<span class="block text-[10px] uppercase tracking-wide opacity-75">Prompt</span>

							<span class="font-medium text-foreground">
								{#if slot.timings?.prompt_per_second}
									{slot.timings.prompt_per_second.toFixed(1)} t/s
								{:else}
									-
								{/if}
							</span>
						</div>

						<div>
							<span class="block text-[10px] uppercase tracking-wide opacity-75">Decode</span>

							<span class="inline-flex items-center gap-0.5 font-medium text-foreground">
								{#if slot.timings?.predicted_per_second}
									<Zap class="h-3 w-3 text-emerald-500" />
									{slot.timings.predicted_per_second.toFixed(1)} t/s
								{:else}
									-
								{/if}
							</span>
						</div>

						<div>
							<span class="block text-[10px] uppercase tracking-wide opacity-75">Generated</span>

							<span class="font-medium text-foreground">
								{decodedTok.toLocaleString()}
								{#if next && next.n_remain >= 0}
									<span class="font-normal text-muted-foreground">
										/ {(decodedTok + next.n_remain).toLocaleString()}
									</span>
								{/if}
							</span>
						</div>

						<div>
							<span class="block text-[10px] uppercase tracking-wide opacity-75">Cache / Ckpts</span
							>

							<span class="font-medium text-foreground">
								{cachedTok.toLocaleString()} tok
								{#if (slot.n_checkpoints ?? 0) > 0}
									<span class="font-normal text-muted-foreground">
										({slot.n_checkpoints} ckpt)
									</span>
								{/if}
							</span>
						</div>
					</div>

					{#if draftN > 0 || slot.params}
						<div
							class="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-border/50 pt-2 text-[11px] text-muted-foreground tabular-nums"
						>
							{#if draftN > 0}
								<span class="text-foreground">
									Spec accept: <strong>{((draftAcc / draftN) * 100).toFixed(1)}%</strong>
									({draftAcc}/{draftN})
								</span>
							{/if}

							{#if slot.params}
								<span>temp {slot.params.temperature.toFixed(2)}</span>

								<span>top_p {slot.params.top_p.toFixed(2)}</span>

								<span>top_k {slot.params.top_k}</span>

								{#if slot.params.n_predict > 0}
									<span>max {slot.params.n_predict}</span>
								{/if}
							{/if}
						</div>
					{/if}
				</div>
			{/each}
		</div>
	{/if}
</div>
