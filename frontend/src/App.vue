<script setup>
import { onMounted } from "vue";
import { appState, closeReportPreview, initAppConfig } from "./composables/useAppState";
import ReportPreviewDrawer from "./components/ReportPreviewDrawer.vue";

onMounted(initAppConfig);
</script>

<template>
  <RouterView v-slot="{ Component }">
    <Transition name="page-fade" mode="out-in">
      <component :is="Component" />
    </Transition>
  </RouterView>

  <ReportPreviewDrawer
    :open="appState.reportPreview.open"
    :url="appState.reportPreview.url"
    :title="appState.reportPreview.title"
    @close="closeReportPreview"
  />
</template>
