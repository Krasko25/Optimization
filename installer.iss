#define MyAppVersion "0.1.1"

[Setup]
SetupIconFile=assets\icon.ico
UninstallDisplayIcon={app}\Optimization.exe
AppName=Optimization
AppVersion={#MyAppVersion}
DefaultDirName={localappdata}\Programs\Optimization
PrivilegesRequired=lowest
OutputDir=installer-output
OutputBaseFilename=Optimization-{#MyAppVersion}-Setup

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Files]
Source: "dist\Optimization\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Optimization"; Filename: "{app}\Optimization.exe"

[Run]
Filename: "{app}\Optimization.exe"; Description: "Запустить Optimization"; Flags: nowait postinstall skipifsilent