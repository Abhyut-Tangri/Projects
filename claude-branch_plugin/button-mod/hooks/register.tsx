import type { Register } from 'claude-code'
import { buildHandoff } from './handoff'

async function branch($: any): Promise<string> {
  const repo = await $.session.repo()
  const cwd: string = repo?.root ?? '.'
  const git = async (...a: string[]) =>
    (await $.process.run(['git', ...a], { cwd })).stdout.trim()
  const name = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
  const messages = await $.session.messages()
  const md = buildHandoff({
    name,
    messages: Array.isArray(messages) ? messages : [],
    branch: await git('branch', '--show-current'),
    status: await git('status', '--short'),
    diffStat: await git('diff', '--stat'),
  })
  const path = `${cwd}/.claude-branches/${name}.md`
  await $.fs.write(path, md)
  await $.process.run(
    ['sh', '-c', 'grep -qxF ".claude-branches/" .git/info/exclude 2>/dev/null || echo ".claude-branches/" >> .git/info/exclude'],
    { cwd },
  )
  await $.ui.copy({ text: `/resume-branch ${name}` })
  $.ui.toast(`Branched: .claude-branches/${name}.md (resume line copied)`)
  return path
}

export const register: Register = on => {
  on('session.start', async ($, e, next) => {
    await $.command.register({ name: 'branch-now', description: 'Save a compact handoff (no model tokens)' })
    return next(e)
  })

  on('command.run', async ($, e, next) => {
    if ((e as any).name !== 'branch-now') return next(e)
    return { text: `Saved ${await branch($)}` }
  })

  on('ui.render', { component: 'AbovePrompt' }, async ($, e, next) => {
    const { Box, Button } = $.ui.resolve(e)
    return (
      <Box>
        <Button key="branch" label="Branch" onPress={() => branch($)} />
      </Box>
    )
  })
}
