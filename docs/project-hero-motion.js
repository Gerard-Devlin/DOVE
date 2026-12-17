const heroParticleGeometry = {
  narrowBand: .006,
  broadBand: .107,
  displacement: .62,
  spriteScale: .59,
  focalScale: 5 / (2 * 3.1 * Math.tan(20 * Math.PI / 180)),
  followTime: -.01667 / Math.log(.98),
  returnTime: -.01667 / Math.log(.99),
};

const heroCanvas = document.querySelector(".hero-particles");

if (heroCanvas) {
  const paint = heroCanvas.getContext("2d");
  if (paint) startHeroMotion(heroCanvas, paint);
}

function startHeroMotion(canvas, paint) {
  const hero = canvas.parentElement;
  const geometry = heroParticleGeometry;
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const pointer = { x: 0, y: 0, active: false };
  const ring = { x: 0, y: 0 };
  let width = 0;
  let height = 0;
  let projection = 1;
  let frame = 0;
  let lastTime = 0;
  let elapsed = 0;
  let inView = true;
  let particles = [];

  const colorStops = [[44, 100, 237], [248, 66, 66], [255, 207, 3]];
  const colors = Array.from({ length: 128 }, (_, index) => {
    const progress = index / 127;
    const segment = progress < .8 ? 0 : 1;
    const mix = segment === 0 ? progress / .8 : (progress - .8) / .2;
    const rgb = colorStops[segment].map((start, i) => Math.round(start + (colorStops[segment + 1][i] - start) * mix));
    return `rgb(${rgb.join(",")})`;
  });

  function smoothstep(from, to, value) {
    const t = Math.max(0, Math.min(1, (value - from) / (to - from)));
    return t * t * (3 - 2 * t);
  }

  function band(distance, radius, thickness) {
    return distance < radius
      ? smoothstep(radius - 2 * thickness, radius, distance)
      : 1 - smoothstep(radius, radius + thickness, distance);
  }

  function populate() {
    let seed = 64512;
    const random = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const gap = .0185;
    const overscan = .07;
    const hExtent = width / projection / 2 + overscan;
    const vExtent = height / projection / 2 + overscan;
    const points = [];
    for (let y = -vExtent; y < vExtent; y += gap) {
      for (let x = -hExtent; x < hExtent; x += gap) {
        const nearX = x + random() * gap;
        const nearY = y + random() * gap;
        const phase = random() * Math.PI * 2;
        if (random() > .1) points.push({ x: nearX, y: nearY, phase });
      }
    }
    particles = points;
  }

  function draw(time) {
    paint.clearRect(0, 0, width, height);
    const radius = .175 + .03 * Math.sin(time) + .02 * Math.cos(3 * time);
    const pointScale = 3.5 * width / 2000 * geometry.spriteScale;
    const scaleX = canvas.width / width;
    const scaleY = canvas.height / height;

    for (const point of particles) {
      const flowX = .013 * Math.sin(point.x * 24 + point.y * 10 + time * 1.67);
      const flowY = .013 * Math.sin(point.y * 22 - point.x * 8 + time * 1.37 + 1.8);
      const dx = point.x - ring.x;
      const dy = point.y - ring.y;
      const distance = Math.hypot(dx, dy);
      const uneven = Math.sin(point.x * 20 + point.y * 16 - time * 1.18) * .004;
      const wide = band(distance + uneven, radius, geometry.broadBand);
      const thin = band(distance, radius, geometry.narrowBand);
      const inside = 1 - smoothstep(radius, radius + geometry.broadBand, distance);
      const noise = Math.sin(point.x * 26 - point.y * 19 + time * 1.4 + point.phase) * .45;
      const background = .55 + Math.cos(point.y * 20 + point.x * 12 - time * 1.22) * .3;
      const strength = thin ** 2 + 3 * wide ** 3 + inside * (.36 + noise * .46) + background ** 2 * .61;
      if (strength < .105) continue;

      const outward = wide ** 2.25 * geometry.displacement / 3.2;
      const x = width / 2 + (point.x + flowX + dx * outward) * projection;
      const y = height / 2 + (point.y + flowY + dy * outward) * projection;
      if (x < -5 || x > width + 5 || y < -5 || y > height + 5) continue;

      const side = strength * pointScale;
      const thickness = side * .49;
      const halfLength = side * .495;
      const angle = Math.atan2(dy, dx) + Math.sin(point.phase + time * .85) * .25;
      const colorNoise = .49 + Math.sin(point.x * 13 + point.y * 7 - time * .69) * .27 +
        Math.cos(point.y * 15 - point.x * 6 + time * .47 + .6) * .22;
      const colorIndex = Math.round(smoothstep(0, .75, colorNoise ** 2) * 127);
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      paint.setTransform(scaleX * cos, scaleY * sin, -scaleX * sin, scaleY * cos, scaleX * x, scaleY * y);
      paint.globalAlpha = smoothstep(.10, .24, strength) * Math.min(1, .48 + strength * .22);
      paint.fillStyle = colors[colorIndex];
      paint.beginPath();
      paint.roundRect(-halfLength, -thickness / 2, 2 * halfLength, thickness, thickness / 2);
      paint.fill();
    }
    paint.setTransform(scaleX, 0, 0, scaleY, 0, 0);
    paint.globalAlpha = 1;
  }

  function tick(time) {
    frame = 0;
    const delta = lastTime ? Math.min(.05, (time - lastTime) / 1000) : 1 / 60;
    lastTime = time;
    elapsed += delta;
    const driftX = Math.sin(elapsed * .67 + .7) * (pointer.active ? .1 : .2);
    const driftY = Math.cos(elapsed * .75 + .4) * .1;
    const targetX = driftX + (pointer.active ? (pointer.x - width / 2) / projection * .875 : 0);
    const targetY = driftY + (pointer.active ? (pointer.y - height / 2) / projection * .875 : 0);
    const smoothing = 1 - Math.exp(-delta / (pointer.active ? geometry.followTime : geometry.returnTime));
    ring.x += (targetX - ring.x) * smoothing;
    ring.y += (targetY - ring.y) * smoothing;
    draw(elapsed);
    if (inView && !document.hidden && !reducedMotion.matches) frame = requestAnimationFrame(tick);
  }

  function syncAnimation() {
    if (!inView || document.hidden || reducedMotion.matches) {
      cancelAnimationFrame(frame);
      frame = 0;
    } else if (!frame && width && height) {
      lastTime = 0;
      frame = requestAnimationFrame(tick);
    }
  }

  function redrawStatic() {
    if (!width || !height) return;
    ring.x = ring.y = 0;
    draw(0);
  }

  function resize() {
    const { width: nextWidth, height: nextHeight } = canvas.getBoundingClientRect();
    if (!nextWidth || !nextHeight) return;
    width = nextWidth;
    height = nextHeight;
    projection = height * geometry.focalScale;
    const ratio = Math.min(2, devicePixelRatio || 1);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    paint.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
    pointer.active = false;
    populate();
    redrawStatic();
    syncAnimation();
  }

  hero.addEventListener("pointermove", event => {
    if (event.pointerType !== "mouse" && event.pointerType !== "pen") return;
    const bounds = canvas.getBoundingClientRect();
    pointer.x = event.clientX - bounds.left;
    pointer.y = event.clientY - bounds.top;
    pointer.active = true;
  }, { passive: true });
  hero.addEventListener("pointerleave", () => { pointer.active = false; });
  reducedMotion.addEventListener("change", () => {
    pointer.active = false;
    if (reducedMotion.matches) redrawStatic();
    syncAnimation();
  });
  document.addEventListener("visibilitychange", syncAnimation);
  new ResizeObserver(resize).observe(hero);
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    if (!inView) pointer.active = false;
    syncAnimation();
  }).observe(hero);
}
