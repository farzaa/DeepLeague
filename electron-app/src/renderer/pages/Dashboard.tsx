import { Activity, Brain, Target, Database, TrendingUp } from 'lucide-react';
import { cn } from '@renderer/lib/utils';

const stats = [
  {
    name: 'Total Models',
    value: '12',
    change: '+2 this month',
    icon: Brain,
    color: 'text-blue-500',
  },
  {
    name: 'Inference Jobs',
    value: '847',
    change: '+124 this week',
    icon: Target,
    color: 'text-green-500',
  },
  {
    name: 'Datasets',
    value: '5',
    change: '+1 this week',
    icon: Database,
    color: 'text-purple-500',
  },
  {
    name: 'Avg. mAP',
    value: '89.4%',
    change: '+2.3% improvement',
    icon: TrendingUp,
    color: 'text-orange-500',
  },
];

const recentModels = [
  {
    name: 'YOLOv11x League Detector',
    map50: 0.894,
    date: '2025-01-15',
    status: 'ready',
  },
  {
    name: 'YOLOv11m Minimap Tracker',
    map50: 0.842,
    date: '2025-01-14',
    status: 'ready',
  },
  {
    name: 'YOLOv11l Ward Detector',
    map50: 0.823,
    date: '2025-01-12',
    status: 'training',
  },
];

export default function Dashboard() {
  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-3xl font-bold mb-2">Dashboard</h1>
        <p className="text-muted-foreground">
          Welcome to DeepLeague 2025 - Your AI-powered League of Legends analysis platform
        </p>
      </div>

      {/* Stats Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {stats.map((stat) => (
          <div key={stat.name} className="glass rounded-xl p-6 hover:bg-card/70 transition-all">
            <div className="flex items-center justify-between mb-4">
              <stat.icon className={cn('w-8 h-8', stat.color)} />
              <Activity className="w-4 h-4 text-muted-foreground" />
            </div>
            <h3 className="text-2xl font-bold mb-1">{stat.value}</h3>
            <p className="text-sm text-muted-foreground mb-1">{stat.name}</p>
            <p className="text-xs text-green-500">{stat.change}</p>
          </div>
        ))}
      </div>

      {/* Recent Models */}
      <div className="glass rounded-xl p-6">
        <div className="flex items-center justify-between mb-6">
          <h2 className="text-xl font-semibold">Recent Models</h2>
          <button className="text-sm text-primary hover:underline">View All</button>
        </div>
        <div className="space-y-3">
          {recentModels.map((model) => (
            <div
              key={model.name}
              className="flex items-center justify-between p-4 rounded-lg bg-secondary/50 hover:bg-secondary transition-colors"
            >
              <div className="flex items-center space-x-4">
                <div className="w-10 h-10 rounded-lg bg-primary/10 flex items-center justify-center">
                  <Brain className="w-5 h-5 text-primary" />
                </div>
                <div>
                  <h3 className="font-medium">{model.name}</h3>
                  <p className="text-sm text-muted-foreground">{model.date}</p>
                </div>
              </div>
              <div className="flex items-center space-x-6">
                <div className="text-right">
                  <p className="text-sm text-muted-foreground">mAP@0.5</p>
                  <p className="font-semibold">{(model.map50 * 100).toFixed(1)}%</p>
                </div>
                <span
                  className={cn(
                    'px-3 py-1 rounded-full text-xs font-medium',
                    model.status === 'ready'
                      ? 'bg-green-500/10 text-green-500'
                      : 'bg-yellow-500/10 text-yellow-500'
                  )}
                >
                  {model.status}
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Quick Actions */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <button className="glass rounded-xl p-6 hover:bg-card/70 transition-all text-left group">
          <Brain className="w-10 h-10 text-primary mb-4 group-hover:scale-110 transition-transform" />
          <h3 className="text-lg font-semibold mb-2">Start Training</h3>
          <p className="text-sm text-muted-foreground">
            Train a new model on your dataset
          </p>
        </button>
        <button className="glass rounded-xl p-6 hover:bg-card/70 transition-all text-left group">
          <Target className="w-10 h-10 text-green-500 mb-4 group-hover:scale-110 transition-transform" />
          <h3 className="text-lg font-semibold mb-2">Run Inference</h3>
          <p className="text-sm text-muted-foreground">
            Analyze VODs with trained models
          </p>
        </button>
        <button className="glass rounded-xl p-6 hover:bg-card/70 transition-all text-left group">
          <Database className="w-10 h-10 text-purple-500 mb-4 group-hover:scale-110 transition-transform" />
          <h3 className="text-lg font-semibold mb-2">Import Dataset</h3>
          <p className="text-sm text-muted-foreground">
            Add new training data
          </p>
        </button>
      </div>
    </div>
  );
}
