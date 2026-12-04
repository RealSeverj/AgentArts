import { createRouter, createWebHistory } from "vue-router";
import LandingView from "./views/LandingView.vue";
import PatientWorkspace from "./views/PatientWorkspace.vue";
import DoctorWorkspace from "./views/DoctorWorkspace.vue";
import ImagingWorkspace from "./views/ImagingWorkspace.vue";
import KnowledgeHubView from "./views/KnowledgeHubView.vue";

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: "/", name: "landing", component: LandingView, meta: { title: "视健康 · 眼底筛查与随访平台" } },
    { path: "/patient", name: "patient", component: PatientWorkspace, meta: { title: "个人眼健康空间 · 视健康" } },
    { path: "/doctor", name: "doctor", component: DoctorWorkspace, meta: { title: "眼科临床阅片工作站 · 视健康" } },
    { path: "/imaging", name: "imaging", component: ImagingWorkspace, meta: { title: "医院眼科拍片室 · 视健康" } },
    { path: "/knowledge", name: "knowledge", component: KnowledgeHubView, meta: { title: "眼科知识库 · 视健康" } },
    { path: "/:pathMatch(.*)*", redirect: "/" },
  ],
});

router.afterEach((to) => {
  if (to.meta?.title) {
    document.title = String(to.meta.title);
  }
});

export default router;
