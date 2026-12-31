# M01 · Windows 端侧部署 · 真机审阅

- 关联：Issue #2，分支 `m01-windows-hip`，代码基线 2a476dc + 本分支提交，复现命令见下。
- 实测时间：2026-12-31 19:25 – 2027-01-01（北京时间），全程本机执行。

## 硬件与环境（doctor 实测）

| 项 | 值 |
| --- | --- |
| CPU | AMD RYZEN AI MAX+ 395 w/ Radeon 8060S |
| GPU | AMD Radeon(TM) 8060S Graphics，驱动 32.0.22032.6002 |
| 内存 | 124 GiB 统一内存 |
| 系统 | Windows 11 x64，build 26300 |
| Python / Node | 3.13.13 / 24.16.0（pnpm 11.7.0 经 corepack） |
| MSVC | VS 2022 Build Tools 17.14.41（C:\BuildTools，SDK 10.0.26100） |
| HIP | THE ROCK ROCm 10.2 gfx1151 发行版（therock-dist-windows-gfx1151-10.2.0.tar.gz，官方 stable.repo.amd.com），AMD clang 24.0.0git (x86_64-pc-windows-msvc)，hipconfig 7.17.26434 |

## 上游与权重

- 引擎 llama.cpp-omni @ de250a94fbeb31711891e702b12963002bf676a7（SHA-1 仓库）。
  因 github.com/codeload 被 DNS 污染（假 IP 57.155.223.240/241，git 通道 ~14KB/s），
  采用 api.github.com 元数据 + GraphQL 批量文本（gzip）+ REST blobs/raw 分段下载，
  逐文件 git blob SHA 校验后以 `git write-tree`/`commit-tree` 精确重建，
  **HEAD 与 pinned SHA 完全一致，tree SHA 一致，工作树零改动**（密码学等价于上游）。
- CPM-o Desktop @ v0.2.75（tag 指向 3998cb09…，SHA-256 仓库）。
  同法重建：**tree SHA 36ea1bb0… 与 upstream.json 钉定值一致（2215 文件全部 blob-SHA256 校验）**；
  原始 commit 对象含 API 不可见的序列化细节无法逐字节复现，故 ryzen.py 采用树级钉定验收
  （upstream.json `desktop_tree`），commit 元数据差异不影响任何构建输入。
- 权重：MiniCPM-o 5.5 Q4_K_M 全 10 组件自 ModelScope 下载，**SHA-256 逐件校验 10/10 通过**（22.97GiB）。
- Windows 兼容补丁：patches/engine-0001-windows-moe-io.patch（MSVC 无 ssize_t/iovec/pread、
  winsock2 头序、NOMINMAX、_getpid、内嵌参考音频临时路径）。ryzen.py checkout 在钉定校验后
  应用本仓补丁集，且仅容忍该补丁集造成的树偏离（`git apply --check -R` 可逆性验证）。

## 构建产物

- `.local/build-hip/bin/llama-omni-server.exe`（75,777,024 B，PE32+ x64），
  构建：vcvars64 + HIP_PATH（THE ROCK）+ `ryzen.py build --backend hip --jobs 10`，
  CMake 确认 `HIP_PLATFORM=amd`、`HIP and hipBLAS found`、`Including HIP backend`。
- HIP 设备探针（hipcc 编译运行）：`count=1 dev0 name=AMD Radeon(TM) 8060S Graphics gcn=gfx1151`。

## 验收表

| 检查项 | 结论 | 证据 |
| --- | --- | --- |
| 制作台与台账 | PASS | panel.py 8770 实测 /data 返回两作品与六平台；unittest 13/13 |
| 排练演示台 | PASS | 001 demo 全链路（伞→免牛奶→拒工牌→校卡齐）；002 三组教学数字判定全部正确 |
| 离线测试 | PASS | `python -m unittest discover -s tests`（13）+ `node --test tests/scene.test.mjs`（7） |
| 编译 | PASS | HIP gfx1151 引擎 + 本仓审查补丁链接成功（见上） |
| 权重 | PASS | 10/10 SHA-256（ModelScope） |
| 引擎 HTTP | UNKNOWN | serve 未在本报告截稿时完成，待补 |
| O5 FC 会话握手 | UNKNOWN | 待 serve 实测（probe.mjs 断言 o5/full_duplex/omni/generate_audio） |
| GPU 执行与卸载 | PARTIAL | 设备枚举= gfx1151 已证；推理期间 offload 层数与 GPU 活动待 serve |
| 实际音视频/打断/工具往返 | UNKNOWN | 需现场授权后实测 |
| 断网复跑 | UNKNOWN | 待测 |

## 复现命令

```powershell
# 工具链（一次性）：VS Build Tools(winget)、THE ROCK ROCm 10.2 gfx1151 解压至 .local\toolchain\rocm
python ryzen.py doctor          # 硬件与工具盘点
python ryzen.py weights         # 权重下载+校验（--hub modelscope）
# MSVC 环境中：
python ryzen.py build --backend hip --jobs 10
python ryzen.py desktop         # CPM-o Desktop pnpm 构建
python ryzen.py serve --backend hip --work 001-backpack
```

环境变量：`HIP_PATH`、`HIP_DEVICE_LIB_PATH=%HIP_PATH%\lib\llvm\amdgcn\bitcode`、
PATH 前置 `%HIP_PATH%\bin;%HIP_PATH%\lib\llvm\bin`。

## 阻塞与下一步

- github.com/codeload DNS 污染导致常规克隆不可行 → 已用 API+GraphQL 校验式重建绕过并记录。
- desktop pnpm 构建与 serve 联调结果在后续提交追加；未测项不臆断。
