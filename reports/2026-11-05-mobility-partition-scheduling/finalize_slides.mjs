import fs from "node:fs/promises";
import {finalizePresentation} from "/root/projects/master-thesis/.tools/artifact-authoring/presentations/container_tools/artifact_tool_utils.mjs";
const root="/root/projects/master-thesis/reports/2026-11-05-mobility-partition-scheduling";
const skill="/root/projects/master-thesis/.tools/artifact-authoring/presentations";
const r=await finalizePresentation({
 workspaceDir:root,candidatePath:root+"/build/discussion-draft.pptx",finalPath:root+"/exports/考虑节点移动性的任务分割与并行调度_修订版.pptx",
 pythonExecutable:"/root/projects/master-thesis/.tools/artifact-authoring/venv/bin/python",
 integrityValidatorPath:skill+"/container_tools/inspect_presentation_package_integrity.py",
 layoutValidatorPath:skill+"/container_tools/inspect_presentation_layout_geometry.py",
 layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-bullet-geometry","--validate-heading-fit",...[2,3,4,5,6,9,11,12,13].flatMap(n=>["--require-native-table-slide",String(n)])],
 explicitTotalSlideCount:14,requiredNativeTableOwnerSlides:[2,3,4,5,6,9,11,12,13],
 fontPolicy:{basis:"design",families:["Noto Sans CJK SC"]},
 verifyArtifactToolImport:true,receiptPath:root+"/qa/presentation-validation-final.json"
});console.log(JSON.stringify(r,null,2));

