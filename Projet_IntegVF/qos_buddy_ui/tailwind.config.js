export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      colors: {
        panel: '#1A1B1E',
        border: '#2C2D31',
        bg: '#0A0B0D',
        text: '#E1E1E6',
        muted: '#8E9299',
      },
    },
  },
  plugins: [],
}