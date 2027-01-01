# E001 · 全双工单元计时校验

这是针对 #8 的可选测量修复，保持 B0-fixed 与原始证据不变。不会启动或验证 CPM-o Desktop。

在 #8 的 long-run-002（去掉预热）里，12 次会话共 228 个单元全部提交，228 次提交耗时均达到或超过 1 秒。每次会话有 18 条 metrics、19 次提交和 18 个 issues。会话内 send→commit P50 的中位数为 17.499 秒，包含排队，不代表首音。

固定引擎 de250a94 的 ws_handler.cpp 在 stream_prefill 返回时读取 fc_unit_index。异步路径只入队，工作线程完成预填充时才递增编号。FcMetricsState 依靠编号拼接 T2W 与解码时间。旧值可能关联上一单元。候选补丁将读取移至两段 decode 成功后，仍在下一次输入之前。没有添加设备同步，也没有使用固定加一的假设。真实修复效果待 Windows 验证。

## Windows 验证

复用已校验的 SDK、权重与两个 packet。下例从项目根目录执行，先确认 $Sdk 指向实际 10.2.0 SDK。每次切换构建前确保端口与 GPU 空闲。R1 的应用目录只放同一 SDK 的 amdhip64_7.dll、rocm_kpack.dll 和 amd_comgr.dll。rocBLAS 和 hipBLAS 继续从 SDK 加载。复核实际模块和哈希。

```powershell
python perf_ryzen.py build --sdk $Sdk --case apm-metrics
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
foreach ($case in @('apm-fix','apm-metrics')) {
    $runArgs = @('--bin', ".local/perf/hip-$case", '--src', ".local/perf/src-$case",
                 '--runtime', 'R1', '--sdk', $Sdk, '--port', '19195')
    foreach ($work in @('001-backpack','002-speed')) {
        $packet = ".local/perf/e000/packet-$($work.Substring(0,3)).json"
        python perf/e000/run_e000.py replay @runArgs --work $work --packet $packet --label "E001-$case-$work"
        if ($LASTEXITCODE -ne 0) { throw "Replay failed for $case $work" }
    }
}
```

- 核对运行目录 result.json 的 stage_completed、客户端退出码、握手、正常关闭以及 session-0.json 的逐单元数据。进程返回零不能代替这些核对。
- 要求新候选分别有 24/24 和 19/19 组唯一 input_id ↔ started.unit_index ↔ committed.unit_index ↔ metrics.unit_index。检查首尾、静音、工具、迟到音频、重复事件及同进程复用，确认 T2W 回调编号与该轮一致。计时缺失、错配或重复时拒绝对应归因。客户端仍保留独立收发时间。不要用新口径覆盖旧结果。
- 分别计算相邻 commit 到达间隔、逐单元 commit_ms − start_ms、未提交队列和最后一帧排空时间。不要用两个分位数相减。缺少逐 kernel 跟踪时只报告算子数或图节点数。验收实际交互另测首音播放、插话停声及正确动作渲染。
- Desktop 联调需把已验证的 B0-fixed + R1 接到 #6 的启动流程，检查前台、8066 网关及 19095 引擎的进程和端点。使用合成素材经前台完成一次有声回答与工具更新，保留脱敏结果。19195 直连以及单独的握手探针均无法代替此验收。
