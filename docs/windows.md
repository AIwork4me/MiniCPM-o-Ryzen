# Windows 部署与验收

## 先区分三层

[MiniCPM-o 5.5](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5_en.md) 提供实时多模态理解、语音与工具调用。模型是 35B-A3B MoE。项目选用 [Q4_K_M 和对应组件](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf)，文件名、字节数和 SHA-256 来自 [Desktop 清单](https://github.com/OpenBMB/CPM-o-Desktop/blob/v0.2.75/packages/admin-server/src/o55/hubs.ts)。

[CPM-o Desktop](https://github.com/OpenBMB/CPM-o-Desktop/blob/main/docs/multiplatform.md) 的 Windows 原生安装包处于实验阶段，使用 WebView2。[内置本地部署](https://github.com/OpenBMB/CPM-o-Desktop/blob/main/docs/local-o55.md) 面向 Apple Silicon。此项目从 v0.2.75 源码构建并使用其 admin-web、admin-server、前台动态 Node 工具和 [原生网关代码](https://github.com/OpenBMB/CPM-o-Desktop/blob/v0.2.75/packages/admin-server/src/o55/gateway.ts)。不修改 macOS 安装器。工具协议按 [上游注册器](https://github.com/OpenBMB/CPM-o-Desktop/blob/main/packages/core/src/plugins/tool-registry/index.ts) 编写。

[llama.cpp-omni](https://github.com/OpenBMB/llama.cpp-omni/tree/de250a94fbeb31711891e702b12963002bf676a7) 负责 C++ 推理。先试 HIP gfx1151，失败后独立构建 Vulkan，再用 CPU 排除协议和模型加载问题。参考 [上游构建文档](https://github.com/OpenBMB/llama.cpp-omni/blob/main/docs/build.md) 和 [AMD 支持矩阵](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html)。支持矩阵无法证明整个模型在本机走了 GPU。先用常规 GGUF，不套用苹果平台的 Metal / LES 配置。

## 准备

Windows x64 建议使用短路径，例如 D:\src\MiniCPM-o-Ryzen。用 Visual Studio 2022 x64 Native Tools 终端或已加载 MSVC 环境的 PowerShell。准备 Git、Python 3.10+、Node.js 22.23.3、pnpm 11.7.0、CMake、Ninja、MSVC C++、Windows SDK 和 curl。HIP 需要与驱动匹配的 AMD HIP SDK、clang/clang++、hipBLAS、rocBLAS。检查 HIP_PATH。Vulkan 需要 SDK 及 glslc。不要覆盖机器现有 Python/ROCm 环境。

HIP 工具链在本机使用 THE ROCK 的 ROCm 10.2 gfx1151 Windows 发行版（官方 tarball `therock-dist-windows-gfx1151-10.2.0.tar.gz`，来自 stable.repo.amd.com），解压到 `.local\toolchain\rocm`。要点：clang/clang++/lld 在 `lib\llvm\bin`（AMD clang 24，MSVC ABI）；hipBLAS/rocBLAS 在 `lib`；构建和 serve 都要设 `HIP_PATH` 指向该目录，PATH 前置 `bin` 与 `lib\llvm\bin`。若 clang 报 cannot find ROCm device library，按上游文档设置 `HIP_DEVICE_LIB_PATH=%HIP_PATH%\lib\llvm\amdgcn\bitcode`。MSVC 头文件来自 VS 2022 Build Tools（vcvars64.bat），构建必须在加载了 MSVC 环境的终端执行。注意 conda 环境可能带有同名 hipconfig，doctor 已按 HIP_PATH 区分。

先运行 `python ryzen.py doctor` 查看设备、驱动、工具可见性与空间。该命令只检测，不安装依赖。10 个组件共 24,663,487,616 字节，建议给源码、依赖和构建预留额外空间。若已有权重，传入含主 GGUF 与四个子目录的父目录。示例使用本地路径，按实际修改。

```powershell
python ryzen.py desktop
python ryzen.py build --backend hip --jobs 6
python ryzen.py weights --hub modelscope
python ryzen.py verify
python ryzen.py serve --backend hip --work 001-backpack
```

- 默认模型目录 .local/models。替换为现有模型时，在 verify、serve 等每条命令加 `--models D:\models\MiniCPM-o-5_5-gguf`。可选 `--hub huggingface`。分步执行和 setup 二选一。下载采用 HTTPS 和断点续传，已有文件不匹配时停止，保留原文件。
- 构建失败时按第一条编译或链接错误定位，记录上游提交和补丁。切换用 `python ryzen.py build --backend vulkan`，serve 同时换后端。cpu 同理。内存紧张时可在 serve 降低 `--layers 32`。只有手工确认总层数、实际卸载层数与设备执行证据后才标注 GPU。仅 CPU、Vulkan、HIP 分开写。
- 引擎日志 .local/engine.log 在每次启动时重写，需要比较时先复制到私有运行目录。排错先看 HTTP 19095/health，再看 8066 网关与 O5 会话，最后看 46300 界面和 8765 工具。端口占用时检查进程归属，不杀未知进程。

## 联调顺序

1. 退出排练版。serve 在回环地址启动独立推理进程，通过官方网关发起不含现场音视频的 FC 会话。必须返回 session.created、o5、full_duplex、omni、generate_audio=true。握手后关闭探测会话。此步没有测模型效果。
2. 浏览器打开 http://127.0.0.1:46300 。设置前台语音端点为 MiniCPM-o / semantic-v5，URL 为 ws://127.0.0.1:8066/v1/realtime 。检查前台选中本机端点。不要启用外部 API、后台委派、云端转录或不需要的工具。若界面要求外部密钥，先检查端点字符串和版本，不输入假密钥绕过。
3. 在工具管理页审核并启用当前作品 Node 工具，勾选前台可见。首作是 packing_update，第二作是 check_speed。重开语音会话前，在前台自定义提示词中加入 brief 的 prompt。若界面找不到设置，检查实际 session.init 里的工具名和提示词，必要时改本地接入并写回补丁。只使用 Node 工具，避免 Windows 不支持的 shell 动态工具。
4. 选择视频模式，确认唯一会话建立后再开始说话。本人许可后才打开相机、麦克风。用耳机控制回声。观察真实语音、模型发起的工具调用、结果返回与 http://127.0.0.1:8765 的状态变化。记录 .local/runs/<ID>/<时间>/handshake.json 和 events.jsonl。工具接收记录本身不能证明调用来自模型，须与 Desktop 事件核对。
5. 每次重新实拍前关掉本轮 serve，再重新运行以清空内存清单，换新会话。第三方应用可能在本地保存音视频和记忆，检查并关闭无关归档、记忆与跨会话复用。断网复跑或检查外联记录后才可宣称全程本地。首次下载依赖或模型与推理时联网分开报告。
6. 若原生 Windows 构建或 FC 仍不通，保留首个可复现失败点。可以完成制作台和素材预演，不能用排练顶替参赛实拍。Windows 以外的路线必须另列。
