/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Vazirmatn', 'Fira Sans', 'sans-serif'],
        mono: ['Fira Code', 'monospace'],
      },
      colors: {
        obsidian: '#050811',
        panel: '#0B1120',
      },
    },
  },
  plugins: [],
}

