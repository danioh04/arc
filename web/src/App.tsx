import { NavLink, Route, Routes } from "react-router-dom";
import BigBoard from "./pages/BigBoard";
import Prospect from "./pages/Prospect";
import Simulator from "./pages/Simulator";

function navLinkClass({ isActive }: { isActive: boolean }): string {
  return `rounded-md border px-3 py-1.5 text-sm font-medium transition ${
    isActive
      ? "border-zinc-900 bg-zinc-900 text-white"
      : "border-zinc-200 bg-zinc-50 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900"
  }`;
}

export default function App() {
  return (
    <div className="min-h-screen bg-zinc-50 text-zinc-900 antialiased">
      <header className="sticky top-0 z-10 border-b border-zinc-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-3">
          <NavLink to="/" className="text-2xl font-semibold tracking-tight">
            Arc
          </NavLink>
          <nav className="flex gap-2">
            <NavLink to="/" end className={navLinkClass}>
              Big board
            </NavLink>
            <NavLink to="/simulator" className={navLinkClass}>
              Simulator
            </NavLink>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-8">
        <Routes>
          <Route path="/" element={<BigBoard />} />
          <Route path="/prospects/:id" element={<Prospect />} />
          <Route path="/simulator" element={<Simulator />} />
          <Route
            path="*"
            element={<p className="text-sm text-zinc-500">That page does not exist. Start from the big board.</p>}
          />
        </Routes>
      </main>
    </div>
  );
}
