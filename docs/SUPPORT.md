# Report a bug

There is no public bug tracker. GitHub Issues is disabled for
[theacidblack/HyperStrata](https://github.com/theacidblack/HyperStrata).

The working channel is the repository's **Security** tab, then **Report a vulnerability**. That
form is private and reaches the owner. Use it for an ordinary bug too, and put **Not a security
report** at the top of the title, so it is not handled as a vulnerability. For an actual security
problem, follow [SECURITY.md](../SECURITY.md).

This is an experimental project run by one person. There is no support contract and no promised
response time. A report with the facts below is the one that can be acted on.

## What to include

1. What you did, in order, and what happened. Name the screen and the key.
2. The exact line the program printed. Copy it; do not retype it from memory.
3. Windows or Linux and its version.
4. The card and the driver: `nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv`
5. The lane on the lab's Build facts line, or the `cuda arch` line from `hyper --version`.
6. Where the engine came from: the lab build, a manual build, or an engine file you installed.
7. The model file name and its architecture as the Architecture page shows it.
8. The context and the KV format from the model editor. The shipped values are 131072 and `q4_0`.
9. Whether run logs were on in Settings, and the log file if they were.
10. The smallest prompt or action that shows the problem.

## What not to include

- An API key, a token, or a private URL.
- A model file. Name it; do not attach 20 GB.
- Your home folder path with your user name. Replace it with `<home>`.
- A screenshot when the text will do. Text can be searched and quoted.

## Before you send

- Check [MAINTENANCE.md](MAINTENANCE.md) for an update, a move or a remove that explains the state.
- Check [INSTALL.md](INSTALL.md), [INSTALL-LINUX.md](INSTALL-LINUX.md) and
  [BUILD-WAYS.md](BUILD-WAYS.md) for the failure table that matches the line.
- If the engine stops at start with a lane sentence, the build was made for another card. Rebuild
  with the card's lane before reporting it.
- If port 8080 is in use, an old server is alive. Stop it and wait about a minute; that is not a
  bug in this project.
