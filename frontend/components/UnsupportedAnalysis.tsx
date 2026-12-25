import type { AnalyzeResponse, CallSiteInfo, UnresolvedCallInfo } from "@/types/analysis";

function Diagnostics({ title, items }: { title: string; items?: string[] }) {
  if (!items?.length) return null;
  return (
    <div>
      <h3 className="mb-1 font-semibold text-zinc-200">{title}</h3>
      <ul className="list-disc space-y-1 pl-5 text-zinc-300">
        {items.map((item, index) => <li key={index}>{item}</li>)}
      </ul>
    </div>
  );
}

// The analyzer can return either a call site or a summarized unresolved call.
function describeCall(call: CallSiteInfo | UnresolvedCallInfo) {
  const line = "lineno" in call ? call.lineno : call.line_number;
  const reason = "reason" in call ? call.reason : call.unresolved_reason;
  return [call.callee_name, line && `line ${line}`, reason].filter(Boolean).join(" · ");
}

export function UnsupportedAnalysis({ result }: { result: AnalyzeResponse }) {
  const time = result.known_time_complexity;
  const space = result.known_space_complexity;

  return (
    <section
      aria-labelledby="unsupported-title"
      aria-live="polite"
      className="space-y-5 rounded-xl border border-amber-500/30 bg-zinc-900/50 p-5 text-sm leading-relaxed wrap-anywhere"
    >
      <div>
        <h2 id="unsupported-title" className="text-lg font-semibold text-amber-300">
          Unsupported analysis
        </h2>
        <p className="text-xs text-zinc-400">Confidence: {result.confidence}</p>
        <p className="mt-3">The analyzer could not establish the overall complexity.</p>
        {result.complexity_reasoning && (
          <p className="mt-1 text-zinc-300">{result.complexity_reasoning}</p>
        )}
      </div>
      {(time || space) && (
        <div className="rounded-lg bg-zinc-800/60 p-3">
          <h3 className="mb-1 font-semibold">Known work only (total unproven)</h3>
          <div className="flex flex-wrap gap-x-6 text-zinc-300">
            {time && <span>Time: <code>{time}</code></span>}
            {space && <span>Space: <code>{space}</code></span>}
          </div>
        </div>
      )}
      <Diagnostics title="Confidence reasons" items={result.confidence_reasons} />
      <Diagnostics title="Limitations" items={result.limitations} />
      <Diagnostics
        title="Unresolved costs"
        items={result.unresolved_costs?.map(({ operation, line, reason }) =>
          [operation, line && `line ${line}`, reason].filter(Boolean).join(" · ")
        )}
      />
      <Diagnostics title="Unresolved calls" items={result.unresolved_calls?.map(describeCall)} />
    </section>
  );
}
