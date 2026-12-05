@echo off
setlocal DisableDelayedExpansion
(goto) 2>nul & set "PROJECT_UNINSTALLER=%~f0" & "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -Command "$t=[IO.File]::ReadAllText($env:PROJECT_UNINSTALLER); $i=$t.IndexOf('# POWERSHELL BODY'+[char]10); if($i -lt 0){$t=$t.Replace(([string][char]13+[char]10),[string][char]10);$i=$t.IndexOf('# POWERSHELL BODY'+[char]10)}; if($i -lt 0){exit 1}; & ([scriptblock]::Create($t.Substring($i)))"
# POWERSHELL BODY
$ErrorActionPreference = 'Stop'
$project = 'diffractive-mnist-classifier'
$expectedSelf = '717b42bfaee6feac1bdb2f04f1737357f07a09f2299a6597d2ed30e20b4d45e1'
$manifest = @'
[
 {
  "path": ".gitignore",
  "hashes": [
   "7a946e715d5d70528eb49daf45f186b35aed1a4e92ec7090fd456047bea9da90",
   "f30bb4000d46ae5115f4bf8d31ea8ce0774e2786f24101b3c0b6671321227c10"
  ]
 },
 {
  "path": "README.md",
  "hashes": [
   "0b516b6d0907a9bc617eff651961376fec944c21ca6486365358f37445b6b733",
   "4741382cdb5b7b4a52245b67f1d7f7c04be42be6bf513c34e63d25c5e4fe9a13",
   "59e6d80b0ece5ad0f7a556dcd8bedfb06c5eecb39ce010d0e095998dcda05103",
   "7dbc9aa6e325a8e05acb7689da11420e82544f0295f583deee1886e1c33d7f80"
  ]
 },
 {
  "path": "experiments/train_d2nn_legacy.py",
  "hashes": [
   "319a6bc277812bba90ed328a68a73d0a4cfa3a4c650e3cc52259f5f20b91bb9f",
   "5b2e5afe4d29136b984a4211d63f5cfb72383eb180c0d25c8f303a4ed1dc3422"
  ]
 },
 {
  "path": "experiments/train_d2nn_v1.py",
  "hashes": [
   "6fb6402589b377ff1f01b641e71d0a42aa2af2571a1660d16e6c065e749268bf",
   "b59b57876921c0200a1e9d5c7ac16b98dd6f3f5bc214f123187d00c399b8015f"
  ]
 },
 {
  "path": "requirements.txt",
  "hashes": [
   "1b5a151ee5bf54d5bd4cc3fc517ce9f2d95580aae9ca3f72789b0cf90dd12314",
   "b3af35821d1dbcab02249b5c23adf2b50f9fe9abbc3702661365ec054f7d10b1"
  ]
 },
 {
  "path": "scripts/check_environment.py",
  "hashes": [
   "2bbbc555dd6c11fc0cf136b123e4897779fa06221d37b26fcebc2de99b61e3f0",
   "e6608abd7051b74d29b192125376999477a06851669838d5eb15da97d21023f3"
  ]
 },
 {
  "path": "scripts/export_numbered_test_labels.py",
  "hashes": [
   "ac1603996906d72bfd3bc34c8de580dc051e72a2dea43de991eb8439873975f4",
   "c6e0cb379f933a126414b8abe97fd6a60304eae0a98fda6d389a8383e24033e2"
  ]
 },
 {
  "path": "scripts/export_prefixed_test_labels.py",
  "hashes": [
   "3f7bde71af31c21514c7cc51c9541a1b5d928769245d29b41c5136dc8c1ff17f",
   "ce6aac447a8b530b4036e1e6a8765ade0a51ba1ad5122449b1a19dfe576aad9d"
  ]
 },
 {
  "path": "scripts/inspect_mnist_idx.py",
  "hashes": [
   "06cb16c2ebdc5d6e1dde6e774baabda6c5ae43e64f2304a7a535bf7f00650a95",
   "2da3bb9fe779875f3c0ffe6f3fa800087258c367ae5d3c3b48112f96a4694002"
  ]
 },
 {
  "path": "scripts/match_images_to_mnist_labels.py",
  "hashes": [
   "0be6dd783e59e175c82fb504da722030473b16e4edaba4b44049234812d769ff",
   "0e19659ba51a62eca41892ea34591f3672cfa62ab02949c9d485422688ff231b"
  ]
 },
 {
  "path": "scripts/mnist_idx_loader.py",
  "hashes": [
   "cef7a2c64c02c763d65e363a65fd0dae01301d6108b9290fdd7804a40e1d6dd7",
   "efcd7d76accd4be185c48db0cad8d056ffc5aae41c160c37376e841a094b3981"
  ]
 },
 {
  "path": "scripts/prepare_mnist.py",
  "hashes": [
   "2d98606184e2052d4a9972b2fbc87c9f79cfe8b19c06b2d393d00cebd06a8fee",
   "c783f69fc9cf269987eab82cd1ed4b5f2a17501db431e41b0d66a94675702320"
  ]
 },
 {
  "path": "scripts/rebuild_image_labels.py",
  "hashes": [
   "760324f88914eb7c11b53638745fe88e42cae5497a9e188c1fcd68e124f92690",
   "ed005a68d8a5b4c4ff2fd10e6b5b7833d224a16d503983b823f9e1db3f1a4de9"
  ]
 },
 {
  "path": "train_d2nn.py",
  "hashes": [
   "997d249fb5db724234e794b270a161b2f0c08366775b94f890b2da5aab958af9",
   "bb404e4df0b0eb0252b9454b44dcc3959a742cd7b222e5ad1880b3d6670fecfe"
  ]
 }
]
'@ | ConvertFrom-Json
# Keep the opened file locked through verification and deletion. Deletion by
# handle avoids deleting a replacement at the same pathname after verification.
Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Microsoft.Win32.SafeHandles;
public static class ProjectFile {
    [StructLayout(LayoutKind.Sequential)]
    struct Info {
        public uint Attributes;
        public System.Runtime.InteropServices.ComTypes.FILETIME Created, Accessed, Written;
        public uint Volume, SizeHigh, SizeLow, Links, IndexHigh, IndexLow;
    }
    [DllImport("kernel32", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern SafeFileHandle CreateFile(string path, uint access, uint share,
        IntPtr security, uint creation, uint flags, IntPtr template);
    [DllImport("kernel32", SetLastError=true)]
    static extern bool GetFileInformationByHandle(SafeFileHandle h, out Info info);
    [DllImport("kernel32", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern uint GetFinalPathNameByHandle(SafeFileHandle h, StringBuilder path, uint len, uint flags);
    [DllImport("kernel32", SetLastError=true)]
    static extern bool SetFileInformationByHandle(SafeFileHandle h, int kind, ref byte delete, uint size);
    [DllImport("kernel32", SetLastError=true)]
    static extern bool GetFileInformationByHandleEx(SafeFileHandle h, int kind, IntPtr buf, uint size);
    static bool HasOnlyDownloadStreams(SafeFileHandle h) {
        const int size = 65536;
        IntPtr buf = Marshal.AllocHGlobal(size);
        try {
            if (!GetFileInformationByHandleEx(h, 7, buf, size)) return false;
            for (int i = 0; i <= size - 24;) {
                int next = Marshal.ReadInt32(buf, i), bytes = Marshal.ReadInt32(buf, i+4);
                if (bytes < 0 || bytes > size-i-24 || bytes%2 != 0) return false;
                string name = Marshal.PtrToStringUni(IntPtr.Add(buf, i+24), bytes/2);
                if (name != "::$DATA" && name != ":Zone.Identifier:$DATA") return false;
                if (next == 0) return true;
                if (next < 24 || next > size-i) return false;
                i += next;
            }
            return false;
        } finally { Marshal.FreeHGlobal(buf); }
    }
    public static bool Match(string path, string[] hashes, bool remove, bool self) {
        // OPEN_REPARSE_POINT; refuse link objects, aliases, and multiply linked files.
        using (var h = CreateFile(path, 0x80000000u | (remove ? 0x10000u : 0u),
                   1, IntPtr.Zero, 3, 0x00200000, IntPtr.Zero)) {
            if (h.IsInvalid) throw new Win32Exception();
            Info info;
            if (!GetFileInformationByHandle(h, out info)) throw new Win32Exception();
            if ((info.Attributes & (0x400 | 0x10)) != 0 || info.Links != 1) return false;
            if (!HasOnlyDownloadStreams(h)) return false;
            var final = new StringBuilder(32768);
            uint n = GetFinalPathNameByHandle(h, final, (uint)final.Capacity, 0);
            if (n == 0 || n >= final.Capacity ||
                !String.Equals(final.ToString(), @"\\?\" + path, StringComparison.Ordinal)) return false;
            using (var stream = new FileStream(h, FileAccess.Read))
            using (var sha = SHA256.Create()) {
                byte[] digest;
                if (self) {
                    string script = new StreamReader(stream, Encoding.UTF8).ReadToEnd().Replace("\r\n","\n");
                    string marker = "$expectedSelf = '" + hashes[0] + "'";
                    if (!script.Contains(marker)) return false;
                    digest = sha.ComputeHash(Encoding.UTF8.GetBytes(script.Replace(marker,
                        "$expectedSelf = '" + new String('0',64) + "'")));
                } else digest = sha.ComputeHash(stream);
                string hash = BitConverter.ToString(digest).Replace("-","").ToLowerInvariant();
                if (Array.IndexOf(hashes, hash) < 0) return false;
                byte yes = 1;
                if (remove && !SetFileInformationByHandle(h, 4, ref yes, 1)) throw new Win32Exception();
                return true;
            }
        }
    }
}
'@
$scriptPath = [IO.Path]::GetFullPath($env:PROJECT_UNINSTALLER)
$root = [IO.Path]::GetDirectoryName($scriptPath)
function Test-Location([string]$path) {
    if (!$path.StartsWith($root + '\', [StringComparison]::Ordinal) -or $path -notmatch '^[A-Za-z]:\\') { return $false }
    for ($dir = [IO.DirectoryInfo]::new([IO.Path]::GetDirectoryName($path)); $dir; $dir = $dir.Parent) {
        if ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint) { return $false }
    }
    return $true
}
function Test-Entry($entry, [bool]$remove) {
    $path = [IO.Path]::GetFullPath([IO.Path]::Combine($root, $entry.path))
    if (!(Test-Location $path)) { return $false }
    return [ProjectFile]::Match($path, [string[]]$entry.hashes, $remove, [bool]$entry.self)
}
if ([IO.Path]::GetFileName($scriptPath) -cne "uninstall-$project.cmd" -or !(Test-Location $scriptPath)) {
    throw '卸载程序名称或所在路径不符合要求。'
}
$full = [IO.Path]::GetFileName($root) -in @($project, "$project-main", "$project-master")
$entries = @($manifest | Where-Object { $full -or $_.single })
if (!$entries.Count) { throw "请在 $project 或 $project-main 项目文件夹中运行。" }
$entries = @($entries | Where-Object { $full -or $_.single } | ForEach-Object {
    if (!$full) { $_.path = $_.single }
    $_
})
$self = [pscustomobject]@{path=[IO.Path]::GetFileName($scriptPath); hashes=@($expectedSelf); self=$true}
if (!(Test-Entry $self $false)) { throw '卸载程序校验失败。' }
if ($full) {
    $verified = $false
    foreach ($key in @($entries | Where-Object { $_.path -in @('README.md', 'train_d2nn.py') })) {
        try { if (Test-Entry $key $false) { $verified = $true; break } } catch {}
    }
    if (!$verified) { throw '无法确认项目目录的身份，已停止。' }
}
Write-Host "项目 $project   目录 $root"
$approved = @()
$retry = $false
foreach ($entry in $entries) {
    $file = Join-Path $root $entry.path
    if (![IO.File]::Exists($file)) { continue }
    try {
        if (Test-Entry $entry $false) { $approved += $entry; Write-Host "将删除  $file" }
        else { Write-Host "保留    $file（内容或路径不匹配）" }
    } catch { $retry = $true; Write-Host "无法核对，保留  $file" }
}
if (!$approved.Count) { Write-Host '没有匹配的项目文件。'; return }
Write-Host "完成后也将删除卸载程序 $scriptPath"
if ((Read-Host "输入 $project 确认删除，直接回车取消") -cne $project) { Write-Host '已取消。'; return }
$keyNames = @('README.md', 'train_d2nn.py')
$sequence = @($approved | Where-Object { $_.path -notin $keyNames }) + @($approved | Where-Object { $_.path -in $keyNames })
foreach ($entry in $sequence) {
    if ($retry -and $full -and $entry.path -in $keyNames) { Write-Host "保留以便重试  $($entry.path)"; continue }
    try {
        if (Test-Entry $entry $true) { Write-Host "已删除  $($entry.path)" }
        else { Write-Host "文件已变化，保留  $($entry.path)"; $retry = $true }
    } catch { $retry = $true; Write-Host "无法删除，保留  $($entry.path)" }
}
if (!$retry) {
    try { if (!(Test-Entry $self $true)) { Write-Host '卸载程序已保留。' } }
    catch { Write-Host '项目文件已处理，卸载程序可手动删除。' }
} else { Write-Host '卸载程序已保留，可关闭占用文件的程序后重试。' }
