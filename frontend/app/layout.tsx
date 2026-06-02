import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: '多智能体 RAG 系统',
  description: '规划器→协调器→专家→总结器 多智能体工作流',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="zh-CN">
      <body className="min-h-screen flex flex-col">
        {/* 顶栏 */}
        <header className="bg-white border-b border-gray-200 px-6 py-3 flex items-center justify-between shadow-sm">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg flex items-center justify-center">
              <span className="text-white font-bold text-sm">R</span>
            </div>
            <div>
              <h1 className="text-lg font-bold text-gray-900">多智能体 RAG 系统</h1>
              <p className="text-xs text-gray-500">规划器 → 协调器 → 专家 → 总结器</p>
            </div>
          </div>
          <div className="flex items-center gap-2 text-sm text-gray-500">
            <span className="w-2 h-2 rounded-full bg-green-500 inline-block"></span>
            系统在线
          </div>
        </header>

        {/* 主体 */}
        <main className="flex-1 flex overflow-hidden">
          {children}
        </main>
      </body>
    </html>
  );
}
