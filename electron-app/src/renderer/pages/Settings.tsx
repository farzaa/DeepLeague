import { Save, Moon, Sun, Monitor } from 'lucide-react';
import { useAppStore } from '@renderer/store/appStore';

export default function Settings() {
  const { config, setConfig } = useAppStore();

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-3xl font-bold mb-2">Settings</h1>
        <p className="text-muted-foreground">
          Configure DeepLeague 2025 to your preferences
        </p>
      </div>

      {/* General Settings */}
      <div className="glass rounded-xl p-6">
        <h2 className="text-xl font-semibold mb-6">General</h2>
        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium mb-2">Theme</label>
            <div className="grid grid-cols-3 gap-3">
              {[
                { value: 'dark', icon: Moon, label: 'Dark' },
                { value: 'light', icon: Sun, label: 'Light' },
                { value: 'auto', icon: Monitor, label: 'Auto' },
              ].map((theme) => (
                <button
                  key={theme.value}
                  onClick={() => setConfig({ theme: theme.value as any })}
                  className={`p-4 rounded-lg border-2 transition-all ${
                    config.theme === theme.value
                      ? 'border-primary bg-primary/10'
                      : 'border-border hover:border-border/50'
                  }`}
                >
                  <theme.icon className="w-6 h-6 mb-2 mx-auto" />
                  <p className="text-sm font-medium">{theme.label}</p>
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="block text-sm font-medium mb-2">Language</label>
            <select className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary">
              <option value="en">English</option>
              <option value="ko">한국어 (Korean)</option>
              <option value="zh">中文 (Chinese)</option>
              <option value="ja">日本語 (Japanese)</option>
            </select>
          </div>
        </div>
      </div>

      {/* GPU Settings */}
      <div className="glass rounded-xl p-6">
        <h2 className="text-xl font-semibold mb-6">GPU Configuration</h2>
        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium mb-2">GPU Device</label>
            <select className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary">
              <option value="cuda:0">CUDA Device 0 (RTX 4090)</option>
              <option value="cuda:1">CUDA Device 1 (RTX 3090)</option>
              <option value="cpu">CPU Only</option>
            </select>
          </div>

          <div className="flex items-center justify-between">
            <div>
              <p className="font-medium">Mixed Precision Training</p>
              <p className="text-sm text-muted-foreground">
                Use FP16 for faster training (requires compatible GPU)
              </p>
            </div>
            <input
              type="checkbox"
              defaultChecked
              className="w-5 h-5 rounded border-border"
            />
          </div>

          <div className="flex items-center justify-between">
            <div>
              <p className="font-medium">cuDNN Benchmark</p>
              <p className="text-sm text-muted-foreground">
                Auto-tune algorithms for your hardware
              </p>
            </div>
            <input
              type="checkbox"
              defaultChecked
              className="w-5 h-5 rounded border-border"
            />
          </div>
        </div>
      </div>

      {/* Backend Settings */}
      <div className="glass rounded-xl p-6">
        <h2 className="text-xl font-semibold mb-6">Backend</h2>
        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium mb-2">Backend URL</label>
            <input
              type="text"
              defaultValue="http://localhost:8000"
              className="w-full px-3 py-2 bg-secondary rounded-lg border border-border focus:outline-none focus:ring-2 focus:ring-primary"
            />
          </div>

          <div className="flex items-center justify-between">
            <div>
              <p className="font-medium">Auto-start Backend</p>
              <p className="text-sm text-muted-foreground">
                Automatically start Python backend when app launches
              </p>
            </div>
            <input
              type="checkbox"
              defaultChecked
              className="w-5 h-5 rounded border-border"
            />
          </div>
        </div>
      </div>

      {/* Save Button */}
      <div className="flex justify-end">
        <button className="px-6 py-3 bg-primary text-primary-foreground rounded-lg hover:bg-primary/90 transition-colors flex items-center space-x-2 font-medium">
          <Save className="w-5 h-5" />
          <span>Save Settings</span>
        </button>
      </div>
    </div>
  );
}
