import { GeistSans } from 'geist/font/sans';
import './style.css';
export const metadata = { title: 'AvtoBaho | Avtomobil narxini baholash', description: 'O‘zbekiston avtomobil e’lonlari asosida narxni hisoblang.' };
export default function Layout({children}) {
  return <html lang="uz"><body className={GeistSans.className}>{children}</body></html>
}
