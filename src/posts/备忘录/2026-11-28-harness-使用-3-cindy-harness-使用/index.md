---
layout: post.njk
post_id: 2026-11-28-harness-使用-3-cindy-harness-使用
archive: 备忘录
title: " Harness 使用 (3)：cindy harness 使用"
date: 2026-11-28
updated: 2026-11-28
tags:
  - post
---
Cindy Harness 使用内置 SSH 功能连接远程服务器时，需要先解锁相应的 SSH 私钥。解锁方式是输入生成 SSH 密钥时设置的 passphrase（密钥口令）。Cindy 的提示如下：

> 输入 passphrase 把这把密钥加载到 ssh-agent。我们把它直接喂给 `ssh-add` 后立刻丢弃，不保存。

然而，大多数人在生成 SSH 密钥时，通常会直接跳过设置 passphrase 的步骤，因此私钥实际上并没有设置口令。在这种情况下，自然也就没有可供输入的 passphrase。

**因此，如果要正常使用 Cindy 的 SSH Agent，正确的做法是：先在本机启用并启动 Windows 的 `ssh-agent` 服务，再手动将私钥加载到 agent 中。**


具体操作如下：

**1. 以管理员身份打开 PowerShell，启用并启动 `ssh-agent` 服务：**

```powershell
Set-Service -Name ssh-agent -StartupType Manual
Start-Service -Name ssh-agent
```

**2. 回到普通（非管理员）PowerShell，将私钥加载到 SSH Agent：**

```powershell
ssh-add "$env:USERPROFILE\.ssh\id_ed25519_bastion"
ssh-add -l
```

如果看到 `Identity added` 提示或成功显示密钥指纹，就说明私钥已经成功加载。

完成以上操作后，回到 Cindy 重试 SSH 连接即可。由于这把私钥在生成时没有设置 passphrase，因此加载过程中无需输入任何口令。
