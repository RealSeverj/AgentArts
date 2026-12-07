<script setup>
import { onMounted } from "vue";
import { appState, closeReportPreview, initAppConfig } from "./composables/useAppState";
import AppTopBar from "./components/AppTopBar.vue";
import ReportPreviewDrawer from "./components/ReportPreviewDrawer.vue";

onMounted(initAppConfig);
</script>

<template>
  <div class="flex h-screen w-screen flex-col overflow-hidden bg-surface-pure text-ink-main">
    <AppTopBar />

    <div class="relative min-h-0 flex-1 overflow-hidden">
      <RouterView v-slot="{ Component }">
        <Transition name="stage-fade" mode="out-in">
          <component :is="Component" />
        </Transition>
      </RouterView>
    </div>

    <ReportPreviewDrawer
      :open="appState.reportPreview.open"
      :url="appState.reportPreview.url"
      :title="appState.reportPreview.title"
      @close="closeReportPreview"
    />
  </div>
</template>
