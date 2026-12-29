<script lang="ts">
	interface Props {
		accentClass?: string;
		class?: string;
		formatValue?: (value: number) => string;
		maxValue?: number;
		subtitle?: string;
		title: string;
		unit?: string;
		values: number[];
	}

	let {
		accentClass = 'text-primary',
		class: className = '',
		formatValue = (v: number) => (v >= 100 ? v.toFixed(0) : v.toFixed(1)),
		maxValue,
		subtitle = '',
		title,
		unit = '',
		values
	}: Props = $props();

	const WIDTH = 240;
	const HEIGHT = 64;
	const PAD_Y = 5;

	let current = $derived(values.length > 0 ? values[values.length - 1] : 0);
	let peak = $derived(values.length > 0 ? Math.max(...values) : 0);
	let average = $derived(
		values.length > 0 ? values.reduce((sum, v) => sum + v, 0) / values.length : 0
	);
	let scaleMax = $derived(Math.max(maxValue ?? 0, peak, 1));

	let geometry = $derived.by(() => {
		if (values.length === 0) {
			return { area: '', line: '' };
		}

		const usableHeight = HEIGHT - PAD_Y * 2;
		const step = values.length > 1 ? WIDTH / (values.length - 1) : WIDTH;
		const points = values.map((value, idx) => {
			const x = values.length > 1 ? idx * step : WIDTH;
			const clamped = Math.max(0, Math.min(scaleMax, value));
			const y = HEIGHT - PAD_Y - (clamped / scaleMax) * usableHeight;

			return { x, y };
		});
		const line = points
			.map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`)
			.join(' ');
		const first = points[0];
		const last = points[points.length - 1];
		const area = `${line} L ${last.x.toFixed(1)} ${HEIGHT} L ${first.x.toFixed(1)} ${HEIGHT} Z`;

		return { area, line };
	});
</script>

<div class={['flex flex-col gap-2 rounded-xl border border-border/70 bg-card p-3.5', className]}>
	<div class="flex items-start justify-between gap-2">
		<div class="min-w-0">
			<div class="text-xs font-medium text-muted-foreground">{title}</div>

			{#if subtitle}
				<div class="truncate text-[11px] text-muted-foreground/80">{subtitle}</div>
			{/if}
		</div>

		<div class="text-right tabular-nums">
			<span class={['text-lg font-semibold tracking-tight', accentClass]}>
				{formatValue(current)}
			</span>

			{#if unit}
				<span class="ml-0.5 text-xs text-muted-foreground">{unit}</span>
			{/if}
		</div>
	</div>

	<div class="relative h-16 w-full overflow-hidden rounded-md bg-muted/35">
		<svg
			aria-label={title}
			class={['h-full w-full', accentClass]}
			preserveAspectRatio="none"
			viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
		>
			<line
				class="stroke-border/60"
				stroke-dasharray="3 3"
				stroke-width="1"
				x1="0"
				x2={WIDTH}
				y1={HEIGHT / 2}
				y2={HEIGHT / 2}
			/>

			{#if geometry.area}
				<path d={geometry.area} fill="currentColor" opacity="0.14" />
			{/if}

			{#if geometry.line}
				<path
					d={geometry.line}
					fill="none"
					stroke="currentColor"
					stroke-linecap="round"
					stroke-linejoin="round"
					stroke-width="2"
					vector-effect="non-scaling-stroke"
				/>
			{/if}
		</svg>
	</div>

	<div class="flex items-center justify-between text-[11px] text-muted-foreground tabular-nums">
		<span>avg {formatValue(average)}{unit ? ` ${unit}` : ''}</span>

		<span>peak {formatValue(peak)}{unit ? ` ${unit}` : ''}</span>
	</div>
</div>
