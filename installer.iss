[Setup]
AppName=EranMatch
AppVersion=1.0
AppPublisher=Eranbiz Studio
DefaultDirName={autopf}\EranMatch
DefaultGroupName=EranMatch
OutputDir=installer_out
OutputBaseFilename=EranMatch-Setup
Compression=lzma2/fast
SolidCompression=no
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes

[Files]
Source: "dist\EranMatch\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\EranMatch"; Filename: "{app}\EranMatch.exe"
Name: "{autodesktop}\EranMatch"; Filename: "{app}\EranMatch.exe"

[Run]
Filename: "{app}\EranMatch.exe"; Description: "Open EranMatch"; Flags: nowait postinstall skipifsilent
