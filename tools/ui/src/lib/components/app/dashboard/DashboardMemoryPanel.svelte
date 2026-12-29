<script lang="ts">
	import { Cpu, HardDrive } from '@lucide/svelte';
	import { Badge } from '$lib/components/ui/badge';
	import type { ApiServerMemory, ApiServerMemoryDevice } from '$lib/types/api';

	interface Props {
		memory: ApiServerMemory | null | undefined;
	}

	let { memory }: Props = $props();

	function formatBytes(bytes: number): string {
		if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';

		const gib = 1024 * 1024 * 1024;
		const mib = 1024 * 1024;

		if (bytes >= gib) {
			return `${(bytes / gib).toFixed(2)} GiB`;
		}

		if (bytes >= mib) {
			return `${(bytes / mib).toFixed(0)} MiB`;
		}

		return `${(bytes / 1024).toFixed(0)} KiB`;
	}

	function segmentPct(bytes: number, denom: number): number {
		if (denom <= 0 || bytes <= 0) return 0;

		return Math.min(100, (bytes / denom) * 100);
	}

	function getDenominator(dev: ApiServerMemoryDevice): number {
		const selfUsed = dev.model + dev.context + dev.compute;

		if (dev.total && dev.total > 0) return dev.total;

		return Math.max(selfUsed, 1);
	}

	function getOtherUsed(dev: ApiServerMemoryDevice): number {
		if (!dev.total || dev.total <= 0 || dev.free === undefined) return 0;

		const selfUsed = dev.model + dev.context + dev.compute;
		const totalUsed = Math.max(0, dev.total - dev.free);

		return Math.max(0, totalUsed - selfUsed);
	}

	let devices = $derived(memory?.devices ?? []);
</script>

<div class="flex flex-col gap-3 rounded-xl border border-border/70 bg-card p-4">
	<div class="flex flex-wrap items-center justify-between gap-2">
		<div class="flex items-center gap-2">
			<HardDrive class="h-4 w-4 text-muted-foreground" />

			<h2 class="text-sm font-semibold">Device & Host Memory</h2>
		</div>

		{#if memory?.n_ctx}
			<Badge class="text-xs tabular-nums" variant="secondary">
				total n_ctx: {memory.n_ctx.toLocaleString()}
			</Badge>
		{/if}
	</div>

	{#if devices.length === 0}
		<p class="text-xs text-muted-foreground">
			Memory breakdown is unavailable for this server instance.
		</p>
	{:else}
		<div class="flex flex-col gap-3.5">
			{#each devices as dev (dev.name)}
				{@const selfUsed = dev.model + dev.context + dev.compute}
				{@const denom = getDenominator(dev)}
				{@const otherUsed = getOtherUsed(dev)}
				{@const hasTotal = Boolean(dev.total && dev.total > 0)}
				{@const usedPct = hasTotal ? ((denom - (dev.free ?? 0)) / denom) * 100 : null}

				<div class="flex flex-col gap-1.5">
					<div class="flex flex-wrap items-center justify-between gap-2 text-xs">
						<div class="flex min-w-0 items-center gap-1.5">
							<Cpu class="h-3.5 w-3.5 shrink-0 text-muted-foreground" />

							<span class="truncate font-medium">{dev.name}</span>

							<Badge class="px-1.5 py-0 text-[10px] uppercase" variant="outline">
								{dev.kind}
							</Badge>
						</div>

						<div class="text-muted-foreground tabular-nums">
							{#if hasTotal && dev.total}
								<span>{formatBytes(selfUsed)} llama</span>

								{#if dev.free !== undefined}
									<span class="mx-1 text-border">/</span>

									<span>{formatBytes(dev.free)} free</span>
								{/if}

								<span class="mx-1 text-border">/</span>

								<span>{formatBytes(dev.total)}</span>

								{#if usedPct !== null}
									<span class="ml-1 font-medium text-foreground">
										({usedPct.toFixed(1)}%)
									</span>
								{/if}
							{:else}
								<span>{formatBytes(selfUsed)} allocated</span>
							{/if}
						</div>
					</div>

					<div class="flex h-2.5 w-full overflow-hidden rounded-full bg-muted/70">
						{#if dev.model > 0}
							<div
								style:width={`${segmentPct(dev.model, denom)}%`}
								class="h-full bg-sky-500"
								title={`Model weights: ${formatBytes(dev.model)}`}
							></div>
						{/if}

						{#if dev.context > 0}
							<div
								style:width={`${segmentPct(dev.context, denom)}%`}
								class="h-full bg-emerald-500"
								title={`KV / Context: ${formatBytes(dev.context)}`}
							></div>
						{/if}

						{#if dev.compute > 0}
							<div
								style:width={`${segmentPct(dev.compute, denom)}%`}
								class="h-full bg-amber-500"
								title={`Compute buffers: ${formatBytes(dev.compute)}`}
							></div>
						{/if}

						{#if otherUsed > 0}
							<div
								style:width={`${segmentPct(otherUsed, denom)}%`}
								class="h-full bg-muted-foreground/35"
								title={`Other process / driver memory: ${formatBytes(otherUsed)}`}
							></div>
						{/if}
					</div>

					<div
						class="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-muted-foreground tabular-nums"
					>
						<span class="inline-flex items-center gap-1">
							<span class="h-2 w-2 rounded-full bg-sky-500"></span>
							Model {formatBytes(dev.model)}
						</span>

						<span class="inline-flex items-center gap-1">
							<span class="h-2 w-2 rounded-full bg-emerald-500"></span>
							Context {formatBytes(dev.context)}
						</span>

						<span class="inline-flex items-center gap-1">
							<span class="h-2 w-2 rounded-full bg-amber-500"></span>
							Compute {formatBytes(dev.compute)}
						</span>

						{#if otherUsed > 0}
							<span class="inline-flex items-center gap-1">
								<span class="h-2 w-2 rounded-full bg-muted-foreground/40"></span>
								Other {formatBytes(otherUsed)}
							</span>
						{/if}
					</div>
				</div>
			{/each}
		</div>
	{/if}
</div>
