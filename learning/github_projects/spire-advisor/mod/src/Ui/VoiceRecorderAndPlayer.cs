using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using Godot;

namespace SpireAdvisor.Ui;

/// <summary>
/// Godot 4 native microphone capture (Hold F2 Push-to-Talk + Sidebar Toggle Hands-Free VAD)
/// and strict sequential non-overlapping TTS WAV audio queue (F3 Toggle).
/// </summary>
public sealed class VoiceRecorderAndPlayer : IDisposable
{
    private const string MicBusName = "SpireMateMicSilent";
    private const int TargetSampleRate = 16000;

    private readonly AudioStreamPlayer _micDriver;
    private readonly AudioStreamPlayer _ttsPlayer;
    private AudioEffectCapture? _captureEffect;
    private int _micBusIdx = -1;
    private bool _micPermissionDenied;

    // Recording state
    private readonly List<short> _pcmMonoBuffer = new List<short>(TargetSampleRate * 15);
    private bool _isPttHeld;
    private bool _isContinuousMicOn;
    private bool _vadInSpeech;
    private double _vadSilenceSec;
    private double _vadSegmentSec;

    // Sequential TTS playback queue (never overlaps!)
    private readonly Queue<byte[]> _ttsWavQueue = new Queue<byte[]>();
    private double _nextTtsAllowedAtSec;

    public bool IsContinuousMicEnabled => _isContinuousMicOn;
    public bool IsPushToTalkActive => _isPttHeld;
    public bool IsActivelyCapturing => _isPttHeld || (_isContinuousMicOn && _vadInSpeech);
    public string StatusHint { get; private set; } = "";

    /// <summary>Invoked on main thread when a complete WAV utterance has been recorded and is ready for STT.</summary>
    public Action<byte[]>? UtteranceCaptured;

    public VoiceRecorderAndPlayer(Node parent)
    {
        _micDriver = new AudioStreamPlayer { Name = "SpireMateMicDriver" };
        _ttsPlayer = new AudioStreamPlayer { Name = "SpireMateTtsPlayer" };
        parent.AddChild(_micDriver);
        parent.AddChild(_ttsPlayer);
    }

    private bool EnsureMicPipeline()
    {
        if (_captureEffect != null && _micBusIdx >= 0) return true;
        if (_micPermissionDenied) return false;

        try
        {
            OS.RequestPermissions();
            _micBusIdx = AudioServer.GetBusIndex(MicBusName);
            if (_micBusIdx < 0)
            {
                AudioServer.AddBus();
                _micBusIdx = AudioServer.BusCount - 1;
                AudioServer.SetBusName(_micBusIdx, MicBusName);
                AudioServer.SetBusMute(_micBusIdx, true); // Never echo user's voice to speakers!
            }
            _captureEffect = new AudioEffectCapture { BufferLength = 4.0f };
            AudioServer.AddBusEffect(_micBusIdx, _captureEffect);

            _micDriver.Bus = MicBusName;
            _micDriver.Stream = new AudioStreamMicrophone();
            StatusHint = "麦克风就绪";
            return true;
        }
        catch (Exception e)
        {
            _micPermissionDenied = true;
            StatusHint = "无法打开麦克风（请检查系统麦克风权限）: " + e.Message;
            Log.Warn(StatusHint);
            return false;
        }
    }

    // A channel change must never flush a private recording into the public room.
    public void CancelCapture()
    {
        _isPttHeld = _isContinuousMicOn = _vadInSpeech = false;
        _vadSilenceSec = _vadSegmentSec = 0;
        if (_micDriver.Playing) _micDriver.Stop();
        _captureEffect?.ClearBuffer();
        _pcmMonoBuffer.Clear();
        StatusHint = "";
    }

    /// <summary>Keyboard F2 Push-to-Talk: press and hold to talk, release to immediately finalize & send WAV.</summary>
    public void SetPushToTalkHeld(bool held)
    {
        if (held == _isPttHeld) return;
        if (held)
        {
            if (!EnsureMicPipeline()) return;
            _isPttHeld = true;
            _pcmMonoBuffer.Clear();
            _captureEffect?.ClearBuffer();
            if (!_micDriver.Playing) _micDriver.Play();
            StatusHint = "🎙️ 正在按住 F2 说话…（松开发送）";
        }
        else
        {
            _isPttHeld = false;
            DrainCaptureFrames(out _);
            if (!_isContinuousMicOn && _micDriver.Playing)
            {
                _micDriver.Stop();
            }
            FlushUtteranceIfValid();
            StatusHint = _isContinuousMicOn ? "🎤 语音输入常开中" : "";
        }
    }

    /// <summary>Sidebar mouse button `[🎤 语音输入]`: click once to keep open (with VAD auto-send), click again to close.</summary>
    public bool ToggleContinuousMic()
    {
        if (!_isContinuousMicOn)
        {
            if (!EnsureMicPipeline()) return false;
            _isContinuousMicOn = true;
            _vadInSpeech = false;
            _vadSilenceSec = 0;
            _vadSegmentSec = 0;
            _pcmMonoBuffer.Clear();
            _captureEffect?.ClearBuffer();
            if (!_micDriver.Playing) _micDriver.Play();
            StatusHint = "🎤 语音常开中（说话停顿自动发送）";
        }
        else
        {
            _isContinuousMicOn = false;
            if (!_isPttHeld && _micDriver.Playing) _micDriver.Stop();
            if (_vadInSpeech) FlushUtteranceIfValid();
            _vadInSpeech = false;
            _pcmMonoBuffer.Clear();
            StatusHint = "";
        }
        return _isContinuousMicOn;
    }

    public void EnqueueTtsWavBase64(string wavB64, bool voiceOutputEnabled)
    {
        if (!voiceOutputEnabled || string.IsNullOrWhiteSpace(wavB64)) return;
        try
        {
            byte[] wavBytes = Convert.FromBase64String(wavB64);
            if (wavBytes.Length > 64 && _ttsWavQueue.Count < 12)
            {
                _ttsWavQueue.Enqueue(wavBytes);
            }
        }
        catch (Exception e)
        {
            Log.Warn("TTS base64 decode skipped: " + e.Message);
        }
    }

    public void StopAndClearTts()
    {
        _ttsWavQueue.Clear();
        if (_ttsPlayer.Playing) _ttsPlayer.Stop();
    }

    public void Tick(double deltaSec, bool voiceOutputEnabled)
    {
        // 1. Pump microphone capture buffer
        if (_isPttHeld)
        {
            DrainCaptureFrames(out _);
        }
        else if (_isContinuousMicOn)
        {
            int added = DrainCaptureFrames(out float rms);
            if (added > 0)
            {
                bool loud = rms >= 0.018f;
                if (loud)
                {
                    if (!_vadInSpeech)
                    {
                        _vadInSpeech = true;
                        _vadSegmentSec = 0;
                    }
                    _vadSilenceSec = 0;
                    _vadSegmentSec += deltaSec;
                }
                else if (_vadInSpeech)
                {
                    _vadSilenceSec += deltaSec;
                    _vadSegmentSec += deltaSec;
                    if (_vadSilenceSec >= 0.75 || _vadSegmentSec >= 12.0)
                    {
                        _vadInSpeech = false;
                        _vadSilenceSec = 0;
                        FlushUtteranceIfValid();
                    }
                }
                else if (_pcmMonoBuffer.Count > TargetSampleRate / 2)
                {
                    // Keep short 0.35s pre-roll while silent
                    int keep = TargetSampleRate / 3;
                    _pcmMonoBuffer.RemoveRange(0, _pcmMonoBuffer.Count - keep);
                }
            }
        }

        // 2. Pump strictly sequential TTS queue (2P finishes -> 0.25s pause -> 3P speaks)
        if (!voiceOutputEnabled)
        {
            if (_ttsPlayer.Playing || _ttsWavQueue.Count > 0) StopAndClearTts();
            return;
        }
        double nowSec = Time.GetTicksMsec() / 1000.0;
        if (_ttsPlayer.Playing)
        {
            _nextTtsAllowedAtSec = nowSec + 0.25;
            return;
        }
        if (_ttsWavQueue.Count > 0 && nowSec >= _nextTtsAllowedAtSec)
        {
            byte[] nextWav = _ttsWavQueue.Dequeue();
            PlayRawWavBytes(nextWav);
        }
    }

    private int DrainCaptureFrames(out float rms)
    {
        rms = 0f;
        if (_captureEffect == null) return 0;
        int avail = _captureEffect.GetFramesAvailable();
        if (avail <= 0) return 0;

        Vector2[] stereo = _captureEffect.GetBuffer(avail);
        if (stereo == null || stereo.Length == 0) return 0;

        float mixRate = Math.Max(8000f, AudioServer.GetMixRate());
        float ratio = mixRate / TargetSampleRate;
        double sumSq = 0;
        int count = 0;
        for (float cursor = 0f; (int)cursor < stereo.Length; cursor += ratio)
        {
            Vector2 f = stereo[(int)cursor];
            float mono = Math.Clamp((f.X + f.Y) * 0.5f, -1f, 1f);
            sumSq += mono * mono;
            count++;
            if (_pcmMonoBuffer.Count < TargetSampleRate * 20)
            {
                _pcmMonoBuffer.Add((short)(mono * 32767f));
            }
        }
        if (count > 0) rms = (float)Math.Sqrt(sumSq / count);
        return count;
    }

    private void FlushUtteranceIfValid()
    {
        // Require at least ~0.25s of audio to avoid empty tap clicks
        if (_pcmMonoBuffer.Count < TargetSampleRate / 4)
        {
            _pcmMonoBuffer.Clear();
            return;
        }
        byte[] wav = EncodePcm16MonoWav(_pcmMonoBuffer, TargetSampleRate);
        _pcmMonoBuffer.Clear();
        UtteranceCaptured?.Invoke(wav);
    }

    private static byte[] EncodePcm16MonoWav(IReadOnlyList<short> samples, int sampleRate)
    {
        int dataBytes = samples.Count * 2;
        byte[] wav = new byte[44 + dataBytes];
        Span<byte> s = wav.AsSpan();
        "RIFF"u8.CopyTo(s.Slice(0, 4));
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(4, 4), 36 + dataBytes);
        "WAVE"u8.CopyTo(s.Slice(8, 4));
        "fmt "u8.CopyTo(s.Slice(12, 4));
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(16, 4), 16);
        BinaryPrimitives.WriteInt16LittleEndian(s.Slice(20, 2), 1); // PCM
        BinaryPrimitives.WriteInt16LittleEndian(s.Slice(22, 2), 1); // Mono
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(24, 4), sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(28, 4), sampleRate * 2);
        BinaryPrimitives.WriteInt16LittleEndian(s.Slice(32, 2), 2);
        BinaryPrimitives.WriteInt16LittleEndian(s.Slice(34, 2), 16);
        "data"u8.CopyTo(s.Slice(36, 4));
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(40, 4), dataBytes);
        for (int i = 0; i < samples.Count; i++)
        {
            BinaryPrimitives.WriteInt16LittleEndian(s.Slice(44 + i * 2, 2), samples[i]);
        }
        return wav;
    }

    private void PlayRawWavBytes(byte[] wavBytes)
    {
        try
        {
            if (wavBytes.Length < 44) return;
            // Parse standard RIFF/WAVE header (supports variable fmt/LIST subchunks from Windows SAPI & macOS say!)
            int channels = 1;
            int sampleRate = 22050;
            int bitsPerSample = 16;
            int dataOffset = -1;
            int dataLen = 0;

            int pos = 12;
            while (pos + 8 <= wavBytes.Length)
            {
                string cid = System.Text.Encoding.ASCII.GetString(wavBytes, pos, 4);
                int clen = BinaryPrimitives.ReadInt32LittleEndian(wavBytes.AsSpan(pos + 4, 4));
                pos += 8;
                if (clen < 0 || pos + clen > wavBytes.Length) break;
                if (cid == "fmt " && clen >= 16)
                {
                    channels = BinaryPrimitives.ReadInt16LittleEndian(wavBytes.AsSpan(pos + 2, 2));
                    sampleRate = BinaryPrimitives.ReadInt32LittleEndian(wavBytes.AsSpan(pos + 4, 4));
                    bitsPerSample = BinaryPrimitives.ReadInt16LittleEndian(wavBytes.AsSpan(pos + 14, 2));
                }
                else if (cid == "data")
                {
                    dataOffset = pos;
                    dataLen = clen;
                    break;
                }
                pos += clen + (clen & 1);
            }
            if (dataOffset < 0 || dataLen <= 0) return;

            AudioStreamWav stream = new AudioStreamWav
            {
                Format = bitsPerSample == 8 ? AudioStreamWav.FormatEnum.Format8Bits : AudioStreamWav.FormatEnum.Format16Bits,
                MixRate = sampleRate,
                Stereo = channels >= 2,
                Data = wavBytes.AsSpan(dataOffset, dataLen).ToArray(),
            };
            _ttsPlayer.Stream = stream;
            _ttsPlayer.Play();
        }
        catch (Exception e)
        {
            Log.Warn("PlayRawWavBytes failed: " + e.Message);
        }
    }

    public void Dispose()
    {
        try
        {
            StopAndClearTts();
            if (_micDriver.Playing) _micDriver.Stop();
        }
        catch { }
    }
}
