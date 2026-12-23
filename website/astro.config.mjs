import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://phystools.github.io',
  base: '/kononect',
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  integrations: [
    starlight({
      title: 'Kononect',
      description:
        'Hardware-Roofline 129 Hz Modded Xbox 360 Kinect 1414/1473, Multikonnect Multi-Camera (PS3 Eye + Multi-Kinect), & Auto-Detected Multi-Vendor GPU 3D Mocap SDK',
      logo: {
        light: './src/assets/kononect-lockup-light.svg',
        dark: './src/assets/kononect-lockup-dark.svg',
        replacesTitle: true,
        alt: 'phystools | Kononect',
      },
      favicon: '/favicon.svg',
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/phystools/kononect' },
      ],
      editLink: {
        baseUrl: 'https://github.com/phystools/kononect/edit/main/website/',
      },
      customCss: ['./src/styles/custom.css'],
      head: [
        { tag: 'link', attrs: { rel: 'preconnect', href: 'https://fonts.googleapis.com' } },
        { tag: 'link', attrs: { rel: 'preconnect', href: 'https://fonts.gstatic.com', crossorigin: '' } },
        {
          tag: 'link',
          attrs: {
            rel: 'stylesheet',
            href: 'https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&family=Roboto+Mono:wght@400;500;700&display=swap',
          },
        },
        {
          tag: 'link',
          attrs: {
            rel: 'stylesheet',
            href: 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css',
          },
        },
        {
          tag: 'script',
          attrs: { type: 'module', src: '/kononect/enhance.js' },
        },
      ],
      sidebar: [
        {
          label: 'Start Here',
          collapsed: false,
          items: [
            { label: 'Overview', link: '/' },
            { label: 'Quickstart (60s Setup)', link: '/quickstart/' },
            { label: 'Kononect Studio & Installer', link: '/studio/' },
            { label: 'Data Collector & Help Train', link: '/contribute/' },
            { label: 'Convert from Stock SDK', link: '/guides/stock-sdk-migration/' },
            { label: "Beginner's Guide & Tutorial", link: '/guides/beginner/' },
          ],
        },
        {
          label: 'Engineering Guides',
          collapsed: false,
          items: [
            { label: 'Multikonnect (Multi-Kinect & PS3 Eye)', link: '/guides/multikonnect/' },
            { label: 'Advanced & Multi-GPU Guide', link: '/guides/advanced/' },
            { label: 'Hardware & Firmware Map (1414 & 1473)', link: '/hardware/firmware-map/' },
            { label: 'Architecture Audit & Optimization', link: '/guides/architecture-audit/' },
            { label: 'v3.0 Status & v3.1+ Roadmap', link: '/roadmap/multi-camera/' },
            { label: 'Next-Gen Occlusion & OOF Research', link: '/roadmap/biomech-occlusion-oof/' },
          ],
        },
        {
          label: 'Benchmarks & Reference',
          collapsed: false,
          items: [
            { label: 'Benchmarks & Silicon Roofline', link: '/benchmarks/' },
            { label: 'Python SDK & CLI Reference', link: '/reference/sdk/' },
            { label: 'Credits & Research Citations', link: '/credits/' },
            { label: 'License (MITNC-1.0)', link: '/license/' },
          ],
        },
        { label: 'Amethyst Plugin ↗', link: 'https://github.com/phystools/kononectplugin' },
        { label: 'phystools Portal ↗', link: 'https://phystools.github.io/' },
      ],
    }),
  ],
});
