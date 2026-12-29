"""Generate shell-native suggestions from argparse's command tree."""

import argparse


def choices(parser: argparse.ArgumentParser, prefix: str = "") -> dict[str, list[str]]:
    entries: dict[str, list[str]] = {prefix: []}
    for action in parser._actions:
        entries[prefix].extend(action.option_strings)
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                entries[prefix].append(name)
                entries.update(choices(child, (prefix + " " + name).strip()))
    return entries


def script(parser: argparse.ArgumentParser, shell: str) -> str:
    tree = choices(parser)
    flags = [word for word in tree[""] if word.startswith("-")]
    for key, words in tree.items():
        if key:
            words.extend(flag for flag in flags if flag not in words)
    if shell == "powershell":
        rows = "\n".join(
            f"  '{key}' = '{' '.join(words)}'" for key, words in tree.items()
        )
        return (
            """Register-ArgumentCompleter -Native -CommandName infercaliper -ScriptBlock {
 param($wordToComplete, $commandAst, $cursorPosition)
 $tree = @{
"""
            + rows
            + """
 }
 $key = ''
 foreach ($element in $commandAst.CommandElements | Select-Object -Skip 1) {
   if ($element.Extent.EndOffset -ge $cursorPosition) { break }
   $next = ($key + ' ' + $element.Extent.Text).Trim()
   if ($tree.ContainsKey($next)) { $key = $next }
 }
 $tree[$key].Split(' ') | Where-Object { $_.StartsWith($wordToComplete) }
}
"""
        )
    cases = "\n".join(
        f"    '{key}') opts='{' '.join(words)}' ;;" for key, words in tree.items()
    )
    keys = "|".join(f"'{key}'" for key in tree if key)
    # Zsh indexes words from one. Use its own completion API and file fallback.
    if shell == "zsh":
        start = """autoload -Uz compinit
(( $+functions[compdef] )) || compinit -D
_infercaliper() {
  local key='' next opts i
  for ((i=2; i<CURRENT; i++)); do
    next="${key:+$key }${words[i]}"
"""
        finish = """  compadd -- ${(s: :)opts} || _files
}
compdef _infercaliper infercaliper
"""
    else:
        start = """_infercaliper() {
  local key='' next opts i
  for ((i=1; i<COMP_CWORD; i++)); do
    next="${key:+$key }${COMP_WORDS[i]}"
"""
        finish = """  COMPREPLY=( $(compgen -W "$opts" -- "${COMP_WORDS[COMP_CWORD]}") )
}
complete -o default -F _infercaliper infercaliper
"""
    return (
        start
        + """
    case "$next" in
      """
        + keys
        + """) key="$next" ;;
    esac
  done
  case "$key" in
"""
        + cases
        + """
  esac
"""
        + finish
    )
