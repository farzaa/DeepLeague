import { Database, Upload, Download, Edit } from 'lucide-react';

export default function Dataset() {
  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold mb-2">Dataset Manager</h1>
          <p className="text-muted-foreground">
            Import, label, and manage training datasets
          </p>
        </div>
        <button className="px-4 py-2 bg-primary text-primary-foreground rounded-lg hover:bg-primary/90 transition-colors flex items-center space-x-2">
          <Upload className="w-4 h-4" />
          <span>Import Dataset</span>
        </button>
      </div>

      {/* Dataset Stats */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="glass rounded-xl p-6">
          <Database className="w-8 h-8 text-primary mb-3" />
          <h3 className="text-2xl font-bold">5</h3>
          <p className="text-sm text-muted-foreground">Total Datasets</p>
        </div>
        <div className="glass rounded-xl p-6">
          <Upload className="w-8 h-8 text-green-500 mb-3" />
          <h3 className="text-2xl font-bold">125,847</h3>
          <p className="text-sm text-muted-foreground">Total Images</p>
        </div>
        <div className="glass rounded-xl p-6">
          <Edit className="w-8 h-8 text-blue-500 mb-3" />
          <h3 className="text-2xl font-bold">1,045,289</h3>
          <p className="text-sm text-muted-foreground">Annotations</p>
        </div>
        <div className="glass rounded-xl p-6">
          <Download className="w-8 h-8 text-purple-500 mb-3" />
          <h3 className="text-2xl font-bold">45.2 GB</h3>
          <p className="text-sm text-muted-foreground">Total Size</p>
        </div>
      </div>

      {/* Datasets List */}
      <div className="glass rounded-xl p-6">
        <h2 className="text-xl font-semibold mb-4">Your Datasets</h2>
        <div className="space-y-3">
          {[
            {
              name: 'League Minimap 100K',
              images: 100000,
              annotations: 850000,
              size: '32.5 GB',
              updated: '2025-01-15',
            },
            {
              name: 'Pro Play VODs 2024',
              images: 15847,
              annotations: 125789,
              size: '8.2 GB',
              updated: '2025-01-12',
            },
            {
              name: 'Custom Dataset 1',
              images: 5000,
              annotations: 42500,
              size: '2.1 GB',
              updated: '2025-01-08',
            },
            {
              name: 'Ward Detection Dataset',
              images: 3000,
              annotations: 18000,
              size: '1.8 GB',
              updated: '2025-01-05',
            },
            {
              name: 'Champion Recognition',
              images: 2000,
              annotations: 9000,
              size: '0.6 GB',
              updated: '2024-12-28',
            },
          ].map((dataset) => (
            <div
              key={dataset.name}
              className="flex items-center justify-between p-4 rounded-lg bg-secondary/50 hover:bg-secondary transition-colors"
            >
              <div className="flex items-center space-x-4">
                <div className="w-12 h-12 rounded-lg bg-primary/10 flex items-center justify-center">
                  <Database className="w-6 h-6 text-primary" />
                </div>
                <div>
                  <h3 className="font-medium">{dataset.name}</h3>
                  <p className="text-sm text-muted-foreground">
                    {dataset.images.toLocaleString()} images • {dataset.annotations.toLocaleString()} annotations
                  </p>
                </div>
              </div>
              <div className="flex items-center space-x-6">
                <div className="text-right">
                  <p className="text-sm text-muted-foreground">Size</p>
                  <p className="font-medium">{dataset.size}</p>
                </div>
                <div className="text-right">
                  <p className="text-sm text-muted-foreground">Updated</p>
                  <p className="font-medium">{dataset.updated}</p>
                </div>
                <div className="flex space-x-2">
                  <button className="p-2 hover:bg-secondary rounded-lg transition-colors">
                    <Edit className="w-4 h-4" />
                  </button>
                  <button className="p-2 hover:bg-secondary rounded-lg transition-colors">
                    <Download className="w-4 h-4" />
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Import Options */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <button className="glass rounded-xl p-6 hover:bg-card/70 transition-all text-left group">
          <Upload className="w-10 h-10 text-blue-500 mb-4 group-hover:scale-110 transition-transform" />
          <h3 className="text-lg font-semibold mb-2">Import from Files</h3>
          <p className="text-sm text-muted-foreground">
            Upload local images and annotations
          </p>
        </button>

        <button className="glass rounded-xl p-6 hover:bg-card/70 transition-all text-left group">
          <Download className="w-10 h-10 text-green-500 mb-4 group-hover:scale-110 transition-transform" />
          <h3 className="text-lg font-semibold mb-2">Download from URL</h3>
          <p className="text-sm text-muted-foreground">
            Import from YouTube or Twitch
          </p>
        </button>

        <button className="glass rounded-xl p-6 hover:bg-card/70 transition-all text-left group">
          <Edit className="w-10 h-10 text-purple-500 mb-4 group-hover:scale-110 transition-transform" />
          <h3 className="text-lg font-semibold mb-2">Annotation Tool</h3>
          <p className="text-sm text-muted-foreground">
            Label images with bounding boxes
          </p>
        </button>
      </div>
    </div>
  );
}
