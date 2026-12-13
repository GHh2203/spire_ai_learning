using System;

namespace SpireAdvisor.Ui;

internal enum MateState { Offline, Relay, Waiting, Ready, Mismatch, Failed }

// Display contract. A connected socket alone does not imply a suitable model.
// Relay traffic is served by another player. Don't claim to know their model.
internal readonly record struct MateLink(MateState State, string Caption, string Detail)
{
    public static MateLink Resolve(bool relay, bool connected, string file, string model,
        string character, string selection, string? error)
    {
        if (relay) return new(MateState.Relay, "房主转发", "由房主的推理服务处理请求");
        if (!connected) return new(MateState.Offline, "等待连接", "未连接推理服务，可检查设置中的地址和端口");
        if (!string.IsNullOrWhiteSpace(error)) return new(MateState.Failed, "切换失败", error);
        if (string.IsNullOrWhiteSpace(file) || string.IsNullOrWhiteSpace(model))
            return new(MateState.Waiting, "等待模型信息", "尚未收到完整的模型标识");
        if (!string.IsNullOrEmpty(character) && !string.Equals(model, character, StringComparison.OrdinalIgnoreCase))
            return new(MateState.Mismatch, "角色不匹配", $"当前 {character}，模型 {model}。请在设置中选择匹配的权重。");
        string mode = string.Equals(selection, "auto", StringComparison.OrdinalIgnoreCase) ? "自动" : "固定";
        return new(MateState.Ready, $"{mode} · {model}", file);
    }
}
