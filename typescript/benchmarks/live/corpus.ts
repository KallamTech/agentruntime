// A small commercial-lease dispute: the documents the live benchmark's tools read.

export interface Doc {
  id: number;
  title: string;
  pages: string[];
}

const BOILER = [
  "Each party represents that it has full power and authority to enter into this agreement and that the person signing on its behalf is duly authorised. ",
  "No failure or delay by either party in exercising any right shall operate as a waiver of that right, nor shall any single or partial exercise preclude any further exercise. ",
  "If any provision is held invalid or unenforceable, the remaining provisions shall continue in full force and effect and the parties shall negotiate a valid replacement in good faith. ",
  "Notices under this agreement shall be in writing and delivered by hand, by registered post, or by email to the addresses set out above, and are deemed received on the next business day. ",
  "This agreement constitutes the entire agreement between the parties and supersedes all prior negotiations, representations and understandings, whether written or oral. ",
  "Headings are for convenience only and do not affect interpretation; words in the singular include the plural and references to a person include a company. ",
];

function filler(n: number, seed: number): string {
  let out = "";
  for (let i = 0; i < n; i++) out += BOILER[(seed + i * 7) % BOILER.length];
  return out;
}

export const DOCS: Doc[] = [
  {
    id: 1,
    title: "Commercial Lease Agreement — Harbour Point Unit 4",
    pages: [
      "COMMERCIAL LEASE AGREEMENT dated 15 February 2024 between Meridian Property Holdings GmbH (the Landlord) and Brightline Coffee Roasters Ltd (the Tenant) for Unit 4, Harbour Point, Kaistrasse 12, Hamburg. Term: five years from 1 March 2024 to 28 February 2029. " +
        filler(4, 1),
      "Clause 4 — Rent. The Tenant shall pay a base rent of EUR 4,250.00 per month, exclusive of VAT, in advance on the first business day of each month. Service charges of EUR 610.00 per month are payable with the rent. Rent increases by 2.5% on each anniversary of the commencement date. " +
        filler(3, 2),
      "Clause 7 — Late payment. Any amount unpaid 10 days after its due date carries a late fee of 5% of the overdue amount and interest at 8 percentage points above the base rate. If rent remains unpaid for 30 days after written demand, the Tenant is in default and the Landlord may terminate under clause 15. " +
        filler(3, 3),
      "Clause 11 — Insurance. The Tenant shall maintain public liability insurance of at least EUR 2,000,000 per occurrence and contents insurance at full replacement value, and shall provide a certificate to the Landlord each year. Clause 12 — Repairs. The Landlord is responsible for the structure, roof and the central heating plant; the Tenant for internal fixtures. " +
        filler(3, 4),
      "Clause 15 — Termination. Either party may terminate at the end of the third year by giving not less than six months' written notice. The Landlord may terminate on the Tenant's default under clause 7 by giving 30 days' written notice. Clause 16 — Deposit. The Tenant has paid a security deposit of EUR 12,750.00, equal to three months' base rent. " +
        filler(3, 5),
    ],
  },
  {
    id: 2,
    title: "Cleaning Services Agreement — Harbour Point",
    pages: [
      "SERVICES AGREEMENT dated 3 April 2024 between Brightline Coffee Roasters Ltd (the Client) and NordClean Facility Services GmbH (the Provider) for daily cleaning of Unit 4, Harbour Point. Fee: EUR 900.00 per month, invoiced monthly in arrears, payable within 14 days. " +
        filler(4, 6),
      "Clause 9 — Term and termination. The agreement runs for an indefinite period. Either party may terminate by giving three months' written notice to the end of a calendar month. The Client may terminate immediately for a material breach not remedied within 10 days of notice. " +
        filler(4, 7),
    ],
  },
  {
    id: 3,
    title: "Rent invoices 2026 (Meridian to Brightline)",
    pages: [
      "INVOICE INV-2026-01, 1 January 2026: base rent EUR 4,465.31, service charge EUR 610.00, total EUR 5,075.31 — PAID 3 January 2026.\nINVOICE INV-2026-02, 1 February 2026: total EUR 5,075.31 — PAID 2 February 2026.\nINVOICE INV-2026-03, 1 March 2026: base rent EUR 4,576.94, service charge EUR 610.00, total EUR 5,186.94 — PAID 4 March 2026.\nINVOICE INV-2026-04, 1 April 2026: total EUR 5,186.94 — PAID 21 April 2026 (late).\n" +
        filler(2, 8),
      "INVOICE INV-2026-05, 1 May 2026: total EUR 5,186.94 — UNPAID.\nINVOICE INV-2026-06, 1 June 2026: total EUR 5,186.94 — UNPAID.\nINVOICE INV-2026-07, 1 July 2026: total EUR 5,186.94 — PART PAID EUR 2,000.00 on 20 July 2026, balance EUR 3,186.94 outstanding.\nINVOICE INV-2026-08, 1 August 2026: total EUR 5,186.94 — PAID 5 August 2026.\n" +
        filler(2, 9),
    ],
  },
  {
    id: 4,
    title: "Email: Brightline to Meridian re heating failure",
    pages: [
      "From: Dana Okafor (Brightline) To: Lukas Brandt (Meridian) Date: 12 May 2026 Subject: Heating out again. Lukas, the central heating in Unit 4 has failed for the third time since March. We had to close the roastery floor on 8, 9 and 11 May because staff could not work below 14 degrees. Under clause 12 this is your responsibility. Until it is fixed we will hold back the May and June rent. We estimate lost revenue of EUR 7,800. Regards, Dana. " +
        filler(2, 10),
    ],
  },
  {
    id: 5,
    title: "Letter: Meridian demand for payment",
    pages: [
      "Meridian Property Holdings GmbH, 2 July 2026. FORMAL DEMAND. Dear Ms Okafor, invoices INV-2026-05 and INV-2026-06 totalling EUR 10,373.88 remain unpaid. Withholding rent is not permitted under the lease. We demand payment within 30 days of this letter, failing which we will treat the Tenant as in default under clause 7 and may terminate under clause 15. The heating contractor attended on 14 May and 2 June 2026. Yours sincerely, Lukas Brandt, Asset Manager. " +
        filler(2, 11),
    ],
  },
  {
    id: 6,
    title: "Heating contractor report — ThermoNord",
    pages: [
      "ThermoNord Service Report. Site: Harbour Point, plant room B. Visits: 14 May 2026 (replaced ignition module, system restored), 2 June 2026 (circulation pump failed, replaced; system restored). Finding: the boiler is 19 years old and beyond economic repair; recommend replacement within 6 months, estimated cost EUR 38,500. Downtime attributable to plant failure: 6 working days in May, 2 in June. " +
        filler(2, 12),
    ],
  },
  {
    id: 7,
    title: "Insurance certificate — Brightline",
    pages: [
      "Certificate of insurance. Insured: Brightline Coffee Roasters Ltd. Insurer: Hanse Mutual. Public liability limit EUR 1,500,000 per occurrence. Contents cover EUR 220,000. Policy period 1 July 2025 to 30 June 2026. " +
        filler(3, 13),
    ],
  },
  {
    id: 8,
    title: "Meeting notes 28 July 2026",
    pages: [
      "Meeting notes, 28 July 2026, Harbour Point. Present: Dana Okafor, Lukas Brandt, Priya Nair (Meridian legal). Meridian offered a rent reduction of 50% for May 2026 in recognition of heating downtime if Brightline pays all other arrears by 31 August 2026. Brightline asked for the boiler to be replaced before winter. No agreement reached; parties to exchange proposals by 15 August 2026. " +
        filler(2, 14),
    ],
  },
];

export function docText(doc: Doc): string {
  return doc.pages.map((p, i) => `[Document ${doc.id}, Page ${i + 1}]\n${p}`).join("\n\n---\n\n");
}

const STOP = new Set(
  "the a an of to in on for and or is are was what which who when how does did do by with under".split(" "),
);

function terms(s: string): string[] {
  return s
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length > 2 && !STOP.has(t));
}

/** Top pages by term overlap, each with its header. */
export function search(query: string, limit = 3, maxChars = 1200): string {
  const q = terms(query);
  const scored: [number, Doc, number][] = [];
  for (const doc of DOCS) {
    doc.pages.forEach((page, i) => {
      const hay = (doc.title + " " + page).toLowerCase();
      const score = q.reduce((n, t) => n + (hay.includes(t) ? 1 : 0), 0);
      if (score) scored.push([score, doc, i]);
    });
  }
  scored.sort((a, b) => b[0] - a[0]);
  if (!scored.length) return "No matching pages.";
  return scored
    .slice(0, limit)
    .map(([, doc, i]) => `[Document ${doc.id}, Page ${i + 1}] ${doc.title}\n${doc.pages[i]!.slice(0, maxChars)}`)
    .join("\n\n---\n\n");
}
