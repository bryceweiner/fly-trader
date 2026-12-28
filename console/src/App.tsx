// Routes: the Streamlit console's paths, kept, plus the logs page.
import { BrowserRouter, Route, Routes } from 'react-router'
import { AppProvider } from './context'
import { FeedbackProvider } from './components/feedback'
import { Layout } from './components/Layout'
import Data from './pages/Data'
import Hyperliquid from './pages/Hyperliquid'
import Logs from './pages/Logs'
import Model from './pages/Model'
import NotFound from './pages/NotFound'
import Overview from './pages/Overview'
import Processes from './pages/Processes'
import RH, { Elysium } from './pages/RH'
import Safety from './pages/Safety'
import SpotData from './pages/SpotData'
import SpotModel from './pages/SpotModel'
import SpotOverview from './pages/SpotOverview'
import SpotTrades from './pages/SpotTrades'
import Trades from './pages/Trades'

export function App() {
  return (
    <BrowserRouter>
      <FeedbackProvider>
        <AppProvider>
          <Layout>
            <Routes>
              <Route path="/" element={<Overview />} />
              <Route path="/trades" element={<Trades />} />
              <Route path="/model" element={<Model />} />
              <Route path="/data" element={<Data />} />
              <Route path="/rh" element={<RH />} />
              <Route path="/ely" element={<Elysium />} />
              <Route path="/spot" element={<SpotOverview />} />
              <Route path="/spot/trades" element={<SpotTrades />} />
              <Route path="/spot/model" element={<SpotModel />} />
              <Route path="/spot/data" element={<SpotData />} />
              <Route path="/perps" element={<Hyperliquid />} />
              <Route path="/hyperliquid" element={<Hyperliquid />} />
              <Route path="/processes" element={<Processes />} />
              <Route path="/safety" element={<Safety />} />
              <Route path="/logs" element={<Logs />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </Layout>
        </AppProvider>
      </FeedbackProvider>
    </BrowserRouter>
  )
}
