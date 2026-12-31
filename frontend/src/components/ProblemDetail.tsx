import type { Problem } from '../types'

export function ProblemDetail({ problem, className }: { problem: Problem; className: string }) {
  return (
    <div className={className} role="alert">
      {problem.message}
      {problem.requestId && <small className="request-id">Request {problem.requestId}</small>}
    </div>
  )
}
