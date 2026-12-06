<template>
  <div class="space-y-4" aria-hidden="true">
    <div class="overflow-hidden rounded-card-compact border border-line-warm bg-night-stage/90 p-4">
      <div class="flex items-center justify-between pb-3">
        <div class="h-4 w-40 animate-pulse rounded-full bg-white/15" />
        <div class="h-7 w-52 animate-pulse rounded-full bg-white/10" />
      </div>
      <div class="h-72 w-full animate-pulse rounded-block bg-white/8" />
    </div>

    <div class="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <div
        v-for="idx in 2"
        :key="idx"
        class="m3-surface space-y-3 rounded-card-compact p-4"
      >
        <div class="h-4 w-36 animate-pulse rounded-full bg-oat-surface" />
        <div class="grid grid-cols-2 gap-3">
          <div class="h-14 animate-pulse rounded-block bg-oat-low" />
          <div class="h-14 animate-pulse rounded-block bg-oat-low" />
        </div>
        <div class="h-20 animate-pulse rounded-block bg-oat-low" />
      </div>
    </div>
  </div>
</template>
