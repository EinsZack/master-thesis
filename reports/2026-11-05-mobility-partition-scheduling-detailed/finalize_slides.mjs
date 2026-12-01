import {finalizePresentation} from '/root/projects/master-thesis/.tools/artifact-authoring/presentations/container_tools/artifact_tool_utils.mjs';
const root='/root/projects/master-thesis/reports/2026-11-05-mobility-partition-scheduling-detailed';
const skill='/root/projects/master-thesis/.tools/artifact-authoring/presentations';
const result=await finalizePresentation({
workspaceDir:root,candidatePath:root+'/build/discussion-draft.pptx',finalPath:root+'/exports/考虑节点移动性的任务分割与并行调度_建模与算法详解版.pptx',
pythonExecutable:'/root/projects/master-thesis/.tools/artifact-authoring/venv/bin/python',
integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',
layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',
layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','21'],
requiredNativeTableOwnerSlides:[21],fontPolicy:{basis:'design',families:['Noto Sans CJK SC']},verifyArtifactToolImport:true,receiptPath:root+'/qa/presentation-validation-final.json'});
console.log(JSON.stringify(result,null,2));
