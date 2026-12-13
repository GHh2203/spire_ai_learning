using System;
using System.Collections.Generic;

namespace SpireAdvisor.Net;

public enum ManagedServerState
{
    Idle,
    Disabled,
    ExternalRemote,
    ExternalRunning,
    NoServerFiles,
    WaitingForModels,
    InstallingPython,
    CreatingVenv,
    InstallingDeps,
    Starting,
    Running,
    NoPython,
    InstallFailed,
    Failed,
}

// Optional desktop controls. The Workshop client has no process manager.
public interface IManagedServer : IDisposable
{
    ManagedServerState State { get; }
    string Detail { get; }
    void Start();
    void Stop();
    void ApplyAutoManageSetting(bool enabled);
    void OpenModelsFolder();
    void RequestRestart();
    void OpenDownloadPage();
    void OpenLogFile();
    void OpenPythonDownloadPage();
    List<string> ScanLocalModelFiles();
}
