import { type Case, type Flow, getAbout, getAlerts, getCase, getFlow, getPeriods, type Period, type Transaction } from "../lib/api.ts";
import { wholeNumber } from "../lib/text.ts";
import { CaseView } from "./case.tsx";
import { Queue } from "./queue.tsx";
import { Reliability, Steps } from "./steps.tsx";

const FIRST_VIEW = 42; // the last step before the model goes stale

type Data = { madeUp: boolean; periods: Period[]; step: number; alerts: Transaction[]; found: Case | null; flow: Flow | null };

/** ?tx= opens a transaction. ?step= opens that step's top alert. */
async function load(query: Record<string, string | string[] | undefined>): Promise<Data> {
  let tx = wholeNumber(query.tx);
  let found = tx === null ? null : await getCase(tx);
  const step = found?.transaction.step ?? wholeNumber(query.step) ?? FIRST_VIEW;
  const [about, periods, alerts] = await Promise.all([getAbout(), getPeriods(), getAlerts(step)]);
  if (tx === null && alerts.length) {
    tx = alerts[0].tx_id;
    found = await getCase(tx);
  }
  return { madeUp: about?.made_up ?? false, periods, step, alerts, found, flow: found && tx !== null ? await getFlow(tx) : null };
}

export default async function Page({ searchParams }: PageProps<"/">) {
  const query = await searchParams;
  let data: Data;
  try {
    data = await load(query);
  } catch (error) {
    console.error(error);
    return (
      <main className="message">
        <h1>The case data isn&rsquo;t available</h1>
        <p>The page can&rsquo;t reach its backend. Start the database and the API, then reload.</p>
      </main>
    );
  }
  const { madeUp, periods, step, alerts, found, flow } = data;
  const period = periods.find((p) => p.step === step);

  return (
    <>
      <header>
        <h1>Bitcoin laundering investigation</h1>
        <p>Pick a time step, open an alert, and follow the money. Alerts are leads for review, not proof of a crime.</p>
      </header>
      {madeUp && (
        <p className="example"><strong>Example data.</strong> Every transaction and result on this page is made up
          to show how the app works.</p>
      )}
      <Steps periods={periods} selected={step} />
      {period && <Reliability period={period} />}
      <div className="workspace">
        <Queue step={step} alerts={alerts} selected={found?.transaction.tx_id} />
        <main id="case">
          {found && flow ? <CaseView found={found} flow={flow} madeUp={madeUp} /> : (
            <div className="message">
              <h2>Nothing to show here</h2>
              <p>There is no {wholeNumber(query.tx) !== null ? "transaction with that number" : `data for step ${step}`}. Pick a step above.</p>
            </div>
          )}
        </main>
      </div>
      <footer>
        {madeUp ? "Data: made-up examples. " : (
          <>Data: <a href="https://github.com/git-disl/EllipticPlusPlus">Elliptic++</a> by Youssef Elmougy and Ling Liu. </>
        )}
        A time step is about two weeks. No wallet addresses are shown.
      </footer>
    </>
  );
}
