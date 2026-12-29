[Setup]
SetupIconFile=assets\icon.ico
UninstallDisplayIcon={app}\Optimization.exe
AppName=Optimization
AppVersion=0.1.0
DefaultDirName={localappdata}\Programs\Optimization
PrivilegesRequired=lowest
OutputDir=installer-output
OutputBaseFilename=Optimization-Setup

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Files]
Source: "dist\Optimization\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Optimization"; Filename: "{app}\Optimization.exe"