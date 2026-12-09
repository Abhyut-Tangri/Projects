// Pure builder: no I/O, so it is easy to test. Keeps the handoff to <= 60 lines.
export type Msg = { role: 'user' | 'assistant'; text: string }

const clip = (s: string, n: number) => {
  const t = s.replace(/\s+/g, ' ').trim()
  return t.length > n ? `${t.slice(0, n - 1)}…` : t
}

export function buildHandoff(opts: {
  name: string
  messages: readonly Msg[]
  branch: string
  status: string
  diffStat: string
}): string {
  const users = opts.messages.filter(m => m.role === 'user' && m.text.trim())
  const goal = users[0] ? clip(users[0].text, 300) : '(unknown)'
  const recent = opts.messages
    .filter(m => m.text.trim())
    .slice(-6)
    .map(m => `- ${m.role === 'user' ? 'You' : 'Claude'}: ${clip(m.text, 220)}`)
  const lines = (s: string, n: number) => s.split('\n').filter(Boolean).slice(0, n)
  const out = [
    `# Handoff: ${opts.name}`,
    '',
    '## Goal',
    goal,
    '',
    '## Recent conversation (auto, newest last)',
    ...recent,
    '',
    '## Next steps',
    '- Continue from the last assistant message above; confirm with the user if unclear.',
    '',
    '## Git state',
    `- branch: ${opts.branch || '(none)'}`,
    ...lines(opts.status, 15).map(l => `- ${l}`),
    ...(opts.diffStat ? ['', '## Diff stat', ...lines(opts.diffStat, 10)] : []),
  ]
  return out.slice(0, 60).join('\n') + '\n'
}
