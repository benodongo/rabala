import Alpine from 'alpinejs';
import { createIcons, ArrowRight, BookOpen, Bot, BrainCircuit, Briefcase, ChartColumn, ChartLine, CircleAlert, CircleCheck, Clock, Cloud, CloudRain, Code, Compass, Database, Download, Droplet, Gauge, Handshake, History, House, Info, Layers, Leaf, Lightbulb, Locate, Map, MapPin, Menu, Moon, OctagonAlert, RefreshCw, Route, Sailboat, Satellite, Scale, Settings, Shuffle, SlidersHorizontal, Thermometer, TriangleAlert, Users, Waves, Wind, Zap } from 'lucide';

createIcons({icons: { ArrowRight, BookOpen, Bot, BrainCircuit, Briefcase, ChartColumn, ChartLine, CircleAlert, CircleCheck, Clock, Cloud, CloudRain, Code, Compass, Database, Download, Droplet, Gauge, Handshake, History, House, Info, Layers, Leaf, Lightbulb, Locate, Map, MapPin, Menu, Moon, OctagonAlert, RefreshCw, Route, Sailboat, Satellite, Scale, Settings, Shuffle, SlidersHorizontal, Thermometer, TriangleAlert, Users, Waves, Wind, Zap } });
Alpine.start();

(function () {
    'use strict';
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    // 1. Submit loading state on every form
    document.querySelectorAll('form').forEach(form => {
        form.addEventListener('submit', () => {
            form.querySelectorAll('button[type="submit"]').forEach(btn => {
                btn.dataset.loading = '1';
                btn.disabled = true;
            });
        });
    });

    // 2. Auto-scroll to first results block after POST
    const results = document.querySelector('[data-results]');
    if (results) {
        requestAnimationFrame(() => {
            results.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' });
        });
    }

    // 3. Reveal on scroll
    const revealEls = document.querySelectorAll('.reveal');
    if (revealEls.length && 'IntersectionObserver' in window) {
        const io = new IntersectionObserver((entries) => {
            entries.forEach(e => {
                if (e.isIntersecting) { e.target.classList.add('in-view'); io.unobserve(e.target); }
            });
        }, { rootMargin: '0px 0px -60px 0px', threshold: 0.08 });
        revealEls.forEach(el => io.observe(el));
    } else {
        revealEls.forEach(el => el.classList.add('in-view'));
    }

    // 4. Count-up for [data-count] numbers
    const countEls = document.querySelectorAll('[data-count]');
    const animateCount = (el) => {
        const target = parseFloat(el.dataset.count);
        const suffix = el.dataset.suffix || '';
        const decimals = parseInt(el.dataset.decimals || '0', 10);
        const dur = 1100;
        const t0 = performance.now();
        const tick = (now) => {
            const p = Math.min(1, (now - t0) / dur);
            const eased = 1 - Math.pow(1 - p, 3);
            el.textContent = (target * eased).toFixed(decimals) + suffix;
            if (p < 1) requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
    };
    if (countEls.length && 'IntersectionObserver' in window && !reduceMotion) {
        const co = new IntersectionObserver((entries) => {
            entries.forEach(e => {
                if (e.isIntersecting) { animateCount(e.target); co.unobserve(e.target); }
            });
        }, { threshold: 0.4 });
        countEls.forEach(el => { el.textContent = '0'; co.observe(el); });
    }

    // 5. Animate confidence bars from 0 → target on reveal
    const fills = document.querySelectorAll('.conf-fill');
    if (fills.length && !reduceMotion) {
        fills.forEach(f => { f.dataset.target = f.style.width; f.style.width = '0%'; });
        requestAnimationFrame(() => {
            setTimeout(() => fills.forEach(f => { f.style.width = f.dataset.target; }), 60);
        });
    }

    // 5b. Mark invalid fields based on adjacent .field-error nodes
    document.querySelectorAll('.field-error').forEach(err => {
        const wrap = err.parentElement;
        if (!wrap) return;
        wrap.querySelectorAll('input, select, textarea').forEach(el => el.classList.add('is-invalid'));
    });

    // 6. Persist form values in localStorage
    document.querySelectorAll('form[data-persist]').forEach(form => {
        const key = 'pchews:' + form.dataset.persist;
        let saved = {};
        try { saved = JSON.parse(localStorage.getItem(key) || '{}'); } catch (_) {}
        form.querySelectorAll('input, select, textarea').forEach(el => {
            if (!el.name || el.type === 'hidden' || el.type === 'submit') return;
            if (saved[el.name] != null && !el.value) el.value = saved[el.name];
            el.addEventListener('change', () => {
                const data = {};
                form.querySelectorAll('input, select, textarea').forEach(x => {
                    if (x.name && x.type !== 'hidden' && x.type !== 'submit') data[x.name] = x.value;
                });
                try { localStorage.setItem(key, JSON.stringify(data)); } catch (_) {}
            });
        });
    });

    // 7. Preset coordinate handler (used by Integrated + Ensemble)
    const PRESETS = {
        kabuto:  [-0.419,   31.893],
        kisumu:  [-0.0917,  34.7680],
        mwanza:  [-2.5164,  32.9175],
        entebbe: [ 0.0500,  32.4600],
    };
    const locSel = document.getElementById('id_location');
    const latIn  = document.getElementById('id_latitude');
    const lonIn  = document.getElementById('id_longitude');
    if (locSel && latIn && lonIn) {
        const applyPreset = () => {
            const v = locSel.value, custom = v === 'custom';
            latIn.readOnly = !custom; lonIn.readOnly = !custom;
            latIn.style.opacity = custom ? '1' : '.6';
            lonIn.style.opacity = custom ? '1' : '.6';
            if (!custom && PRESETS[v]) {
                latIn.value = PRESETS[v][0];
                lonIn.value = PRESETS[v][1];
            }
        };
        locSel.addEventListener('change', applyPreset);
        applyPreset();

        // 8. Geolocate button
        const geoBtn = document.querySelector('[data-geolocate]');
        if (geoBtn && 'geolocation' in navigator) {
            geoBtn.addEventListener('click', () => {
                geoBtn.dataset.loading = '1';
                geoBtn.disabled = true;
                navigator.geolocation.getCurrentPosition(
                    (pos) => {
                        locSel.value = 'custom';
                        applyPreset();
                        latIn.value = pos.coords.latitude.toFixed(4);
                        lonIn.value = pos.coords.longitude.toFixed(4);
                        geoBtn.dataset.loading = '0';
                        geoBtn.disabled = false;
                    },
                    () => {
                        geoBtn.dataset.loading = '0';
                        geoBtn.disabled = false;
                        alert('Could not get location. Please enter coordinates manually.');
                    },
                    { enableHighAccuracy: false, timeout: 8000, maximumAge: 60000 }
                );
            });
        } else if (geoBtn) {
            geoBtn.style.display = 'none';
        }
    }
})();
